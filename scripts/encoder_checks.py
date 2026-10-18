"""GPU preflight for the encoder experiment. Exits non-zero on any failure.

1. Encoder: output shape, aggregator == pretrained Stage 2 at init.
2. Gradients per phase: P1 only encoder (finite, non-zero); P2 also Stage 3.
3. Largest allowed task: fwd+bwd peak memory (P2) and teacher distillation (P0).
4. Checkpoint round-trip through load_finetuned + TSPFNClassifier (1 and 8 estimators).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tabpfn.architectures.interface import PerformanceOptions

from tsfm.data.common import DataConfig, Meta, Rng, finalize
from tsfm.encoder_train import configure_phase, distill_loss
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, TSPFNClassifier, load_finetuned, load_tspfn
from tsfm.train import task_loss

ROOT = Path(__file__).resolve().parents[1]


def big_tasks(dc: DataConfig):
    rng = Rng(0, torch.device("cuda"))
    for L in (dc.max_len, 64):
        R = min(dc.max_rows, dc.max_cells // (dc.width or L), dc.max_series_cells // L)
        meta = Meta(R, L, 10, torch.full((10,), 0.1, device="cuda"))
        y = torch.multinomial(meta.class_probs, R, replacement=True, generator=rng.g)
        yield R, L, finalize(torch.randn(R, L, device="cuda", generator=rng.g), y, dc, rng, "mem")


def main(cfg_p0, cfg_p2):
    enc = cfg_p2["encoder"]
    model = load_tspfn(None, encoder=enc).cuda().train()
    agg, st2 = model.encoder.aggregator.state_dict(), model.column_aggregator.state_dict()
    assert all(torch.equal(agg[k], st2[k]) for k in st2), "aggregator != pretrained Stage 2"
    out = model.encoder(torch.randn(40, 1, 300, device="cuda"), 30)
    assert out.shape == (1, 40, 4, model.config.embed_dim), out.shape
    print(f"[encoder] out {tuple(out.shape)}  params "
          f"{sum(p.numel() for p in model.encoder.parameters()):,}", flush=True)

    dc = DataConfig(**cfg_p2["data"])
    perf = PerformanceOptions(force_recompute_layer=True)
    for phase in ("P1", "P2"):
        configure_phase(model, phase, cfg_p2["train"] | {"lr_icl": 1e-5})
        for R, L, task in big_tasks(dc):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            loss, _ = task_loss(model, task, perf)
            loss.backward()
            torch.cuda.synchronize()
            g = {n: q.grad for n, q in model.named_parameters() if q.grad is not None}
            assert all(torch.isfinite(v).all() for v in g.values()), "nonfinite gradients"
            assert any(n.startswith("encoder.") and v.abs().sum() > 0 for n, v in g.items()), "no encoder grad"
            has_icl = any(n.startswith("icl_blocks.") for n in g)
            assert has_icl == (phase == "P2"), f"{phase}: Stage 3 grads present={has_icl}"
            assert not any(n.startswith(("x_embed.", "feature_distribution_embedder.", "column_aggregator."))
                           for n in g), "unused TabPFN stages got gradients"
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[{phase}] rows={R} L={L}  peak {peak:.1f} GB  fwd+bwd {time.time() - t0:.2f}s", flush=True)
            assert peak < 70, "too close to 80 GB"
            model.zero_grad(set_to_none=True)

    teacher = load_finetuned(ROOT / cfg_p0["teacher"]).cuda().eval()
    configure_phase(model, "P0", cfg_p0["train"])
    for R, L, task in big_tasks(DataConfig(**cfg_p0["data"])):
        torch.cuda.reset_peak_memory_stats()
        loss = distill_loss(model, teacher, task, True)
        loss.backward()
        assert torch.isfinite(loss), "nonfinite distill loss"
        print(f"[P0] rows={R} L={L}  mse {loss.item():.3f}  peak "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        model.zero_grad(set_to_none=True)
    del teacher

    tmp = ROOT / "runs" / "roundtrip_enc.pt"
    with torch.no_grad():
        model.encoder.patch_embed.bias.add_(0.01)  # make it differ from init
    torch.save({"model": model.state_dict(), "encoder": model.encoder_cfg, "stage0": None,
                "stage1b": None, "base_ckpt": DEFAULT_BASE_CKPT, "step": 0}, tmp)
    loaded = load_finetuned(tmp)
    assert torch.equal(loaded.encoder.patch_embed.bias.cpu(), model.encoder.patch_embed.bias.cpu())
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 100)).astype(np.float32)
    y = np.repeat(["a", "b", "c"], 20)
    X[y == "b", 30:40] += 3
    for n in (1, 8):
        clf = TSPFNClassifier(loaded, n_estimators=n).fit(X[::2], y[::2])
        print(f"[roundtrip] e{n} toy acc={(clf.predict(X[1::2]) == y[1::2]).mean():.2f}", flush=True)
    tmp.unlink()
    print("[checks] PASSED", flush=True)


if __name__ == "__main__":
    load = lambda p: yaml.safe_load(Path(p).read_text())  # noqa: E731
    main(load(sys.argv[1]), load(sys.argv[2]))
