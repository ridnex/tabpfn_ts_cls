"""Fail-fast GPU checks before parallel training; reload smoke after training."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.model_loading import load_model

from tsfm.data.common import DataConfig
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_tspfn, load_finetuned, TSPFNClassifier
from tsfm.parallel_train import configure_phase, gradient_metrics, gate_metrics, restore_training, lr_lambda
from tsfm.train import task_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = DataConfig(max_rows=64, max_len=65, generators={"sensitive": 1.0})
    sampler = TaskSampler(cfg, "cuda", 9)
    task = sampler.sample()
    x = torch.cat([task.x_train, task.x_test])[:, None]
    y = task.y_train.float()
    perf = PerformanceOptions(use_chunkwise_inference=False)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        assert state["step"] == 200
        model = load_finetuned(args.checkpoint).cuda().eval()
        duplicate = load_finetuned(args.checkpoint).cuda().eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x, y, performance_options=perf),
                                       duplicate(x, y, performance_options=perf), atol=0, rtol=0)
        del duplicate
        tc = state["config"]["train"]
        opt = torch.optim.AdamW(configure_phase(model, "A", tc["lr"]))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, 200, 10))
        restore_training(state, opt, sched, sampler)
        expected = sampler.sample()
        restore_training(state, opt, sched, sampler)
        actual = sampler.sample()
        assert torch.equal(expected.x_train, actual.x_train)
        assert torch.equal(expected.y_test, actual.y_test)
        loss, _ = task_loss(model.train(), actual, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        assert gradient_metrics(model)["branch_grad"] > 0
        opt.step()
        clf = TSPFNClassifier(model)
        clf.fit(task.x_train.cpu().numpy(), task.y_train.cpu().numpy())
        proba = clf.predict_proba(task.x_test.cpu().numpy())
        assert np.isfinite(proba).all()
        np.testing.assert_allclose(proba.sum(1), 1, atol=1e-5)
        configure_phase(model, "B", 5e-5, 1e-5)
        assert all(not p.requires_grad for n, p in model.named_parameters() if n.endswith("rope.freqs"))
        model.train().zero_grad(set_to_none=True)
        loss, _ = task_loss(model, actual, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        assert gradient_metrics(model)["stage2_grad"] > 0
        print("[PASS] checkpoint roundtrip, optimizer/RNG restore, next step, inference", flush=True)
        print(json.dumps(gate_metrics(model)), flush=True)
        Path("runs/parallel_smoke/PASSED").write_text("200 steps and reload checks passed\n")
        return

    base, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
    base.cuda().eval()
    model = load_tspfn(None, temporal={"channels": 64, "gate_init": -12.0}).cuda().eval()
    # Test odd lengths and chunked/nonchunked paths on a fixed synthetic set.
    differences = []
    for task in sampler.fixed_set(8, 111):
        x = torch.cat([task.x_train, task.x_test])[:, None]
        y = task.y_train.float()
        with torch.no_grad():
            ref = base(x, y, performance_options=perf)
            model.temporal_enabled = False
            disabled = model(x, y, performance_options=perf)
            torch.testing.assert_close(ref, disabled, atol=1e-4, rtol=0)
            model.temporal_enabled = True
            enabled = model(x, y, performance_options=perf)
            differences.append((ref.softmax(-1) - enabled.softmax(-1)).abs().mean().item())
            # -inf gates exercise the new attention path with temporal keys masked.
            with torch.no_grad():
                model.temporal.gates.fill_(-torch.inf)
                masked = model(x, y, performance_options=perf)
                model.temporal.gates.fill_(-12)
            torch.testing.assert_close(ref, masked, atol=1e-4, rtol=1e-5)
            chunked = model(x, y, performance_options=PerformanceOptions(use_chunkwise_inference=True))
            torch.testing.assert_close(enabled, chunked, atol=1e-4, rtol=1e-4)
    assert np.mean(differences) < 1e-3, differences
    with torch.no_grad():
        x_long = torch.randn(3000, 1, 17, device="cuda")
        y_long = (torch.arange(1500, device="cuda") % 3).float()
        full = model(x_long, y_long, performance_options=perf)
        chunked = model(x_long, y_long, performance_options=PerformanceOptions(use_chunkwise_inference=True))
        torch.testing.assert_close(full, chunked, atol=1e-4, rtol=1e-4)
    print(f"[PASS] disabled/masked equivalence, initial probability delta={np.mean(differences):.3g}", flush=True)
    # H is not modified by either the branch or aggregator.
    h = torch.randn(1, 3, 17, model.config.embed_dim, device="cuda")
    saved = h.clone()
    from tsfm.model.parallel import aggregate_parallel, aligned_rope
    with torch.no_grad():
        aggregate_parallel(model.column_aggregator, h, model.temporal(h), model.temporal.gates)
    assert torch.equal(h, saved)
    rope = model.column_aggregator.rope
    if rope is not None:
        nc = model.column_aggregator.num_cls_tokens
        hd = model.column_aggregator.blocks[0].attention.head_dim
        q = torch.randn(1, 1, nc + 17, hd, device="cuda")
        q = torch.cat([q, q[..., nc:, :]], dim=-2)
        rotated = aligned_rope(q, rope, nc + 17, nc)
        torch.testing.assert_close(rotated[..., nc:nc + 17, :], rotated[..., nc + 17:, :], atol=0, rtol=0)
    del base
    gc.collect()
    torch.cuda.empty_cache()
    for phase in ("A", "B"):
        model.train().zero_grad(set_to_none=True)
        optimizer = torch.optim.AdamW(configure_phase(model, phase, 5e-5, 1e-5))
        before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        loss, _ = task_loss(model, task, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        gradients = gradient_metrics(model)
        assert gradients["branch_grad"] > 0 and gradients["gate_grad"] > 0
        assert phase == "A" or gradients["stage2_grad"] > 0
        optimizer.step()
        for n, p in model.named_parameters():
            if n in before:
                assert torch.equal(p, before[n]), n
        print(f"[PASS] phase {phase}: {gradients}, frozen parameters unchanged", flush=True)
        del before, optimizer
    # Full configured cell/length limits must fit before full training submission.
    configure_phase(model, "B", 5e-5, 1e-5)
    from tsfm.data.common import Task
    for rows, length in ((292, 1024), (2000, 150)):
        model.zero_grad(set_to_none=True)
        n = rows // 2
        series = torch.randn(rows, length, device="cuda")
        labels = torch.arange(rows, device="cuda") % 10
        stress = Task(series[:n], labels[:n], series[n:], labels[n:], 10, "stress")
        torch.cuda.reset_peak_memory_stats()
        loss, _ = task_loss(model, stress, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        assert torch.isfinite(loss)
        print(f"[PASS] stress {rows}x{length}: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    print("[PASS] all preflight checks", flush=True)


if __name__ == "__main__":
    main()
