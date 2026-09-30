"""Synthetic-only finetuning for the parallel temporal experiment."""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from tabpfn.architectures.interface import PerformanceOptions

from tsfm.data.common import DataConfig
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_tspfn
from tsfm.train import task_loss, lr_lambda

ROOT = Path(__file__).resolve().parents[2]


def configure_phase(model, phase, lr, stage2_lr=None, weight_decay=0.01):
    if phase not in ("A", "B"):
        raise ValueError(phase)
    groups = {"branch": [], "gates": [], "stage2": []}
    for name, p in model.named_parameters():
        key = ("gates" if name == "temporal.gates" else
               "branch" if name.startswith("temporal.") else
               "stage2" if phase == "B" and name.startswith("column_aggregator.")
               and not name.endswith("rope.freqs") else None)
        p.requires_grad_(key is not None)
        p.grad = None
        if key:
            groups[key].append(p)
    return [{"params": ps, "lr": stage2_lr if key == "stage2" else lr,
             "weight_decay": 0.0 if key == "gates" else weight_decay, "name": key}
            for key, ps in groups.items() if ps]


def gate_metrics(model):
    return {f"gate_{i}": float(v) for i, v in enumerate(model.temporal.gates.detach().cpu())}


def gradient_metrics(model):
    squares = {"branch_grad": 0.0, "gate_grad": 0.0, "stage2_grad": 0.0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise AssertionError(f"Frozen parameter received gradient: {name}")
            continue
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Nonfinite gradient: {name}")
        key = ("gate_grad" if name == "temporal.gates" else
               "branch_grad" if name.startswith("temporal.") else "stage2_grad")
        squares[key] += p.grad.float().square().sum().item()
    return {k: math.sqrt(v) for k, v in squares.items()}


@torch.no_grad()
def validate(model, sampler, n, seed):
    model.eval()
    by_family = {}
    losses, accs = [], []
    for task in sampler.fixed_set(n, seed):
        loss, acc = task_loss(model, task, PerformanceOptions(use_chunkwise_inference=True))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        losses.append(loss.item())
        accs.append(acc)
        by_family.setdefault(task.generator, []).append((loss.item(), acc))
    out = {"val_loss": np.mean(losses).item(), "val_acc": np.mean(accs).item()}
    for family, values in sorted(by_family.items()):
        out[f"loss_{family}"] = float(np.mean([v[0] for v in values]))
        out[f"acc_{family}"] = float(np.mean([v[1] for v in values]))
    model.train()
    return out


def append_csv(path, row):
    new = not path.exists()
    fields = list(row)
    if not new:
        with path.open() as f:
            fields = next(csv.reader(f))
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path, model, cfg, step, metrics, opt, scheduler, sampler, best):
    state = {"model": model.state_dict(), "stage1b": None,
             "architecture": "parallel", "temporal": model.temporal_cfg,
             "base_ckpt": cfg.get("base_ckpt", DEFAULT_BASE_CKPT),
             "config": cfg, "step": step, "metrics": metrics, "best": best,
             "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
             "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
             "sampler_rng": sampler.rng.g.get_state(),
             "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_training(state, opt, scheduler, sampler):
    opt.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    sampler.rng.g.set_state(state["sampler_rng"].cpu())
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])


def main():
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    assert cfg["architecture"] == "parallel"
    tc = cfg["train"]
    seed = tc.get("seed", 0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"Use --resume for {out}")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    model = load_tspfn(None, cfg.get("base_ckpt", DEFAULT_BASE_CKPT), temporal=cfg["temporal"])
    state = None
    if args.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError("Resume configuration differs from checkpoint")
        model.load_state_dict(state["model"])
    elif cfg.get("init"):
        initial = torch.load(ROOT / cfg["init"], map_location="cpu", weights_only=False)
        model.load_state_dict(initial["model"])
        del initial
    model.cuda().train()
    opt = torch.optim.AdamW(configure_phase(model, cfg["phase"], tc["lr"],
                           tc.get("stage2_lr"), tc.get("weight_decay", 0.01)))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[model] trainable={sum(p.numel() for p in params)} phase={cfg['phase']}", flush=True)
    steps = tc["steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(
        s, steps, max(1, int(tc.get("warmup_frac", 0.05) * steps))))
    sampler = TaskSampler(DataConfig(**cfg["data"]), "cuda", seed)
    val_sampler = TaskSampler(DataConfig(**cfg.get("validation_data", cfg["data"])), "cuda")
    best, start = float("inf"), 0
    if state:
        restore_training(state, opt, scheduler, sampler)
        best, start = state["best"], state["step"]
        del state
    perf = PerformanceOptions(force_recompute_layer=True)
    def run_val(step):
        nonlocal best
        m = validate(model, val_sampler, tc["val_size"], tc.get("val_seed", 12345))
        m.update(gate_metrics(model))
        m["step"] = step
        improved = m["val_loss"] < best
        best = min(best, m["val_loss"])
        append_csv(out / "val_log.csv", m)
        save_checkpoint(out / "last.pt", model, cfg, step, m, opt, scheduler, sampler, best)
        if improved:
            save_checkpoint(out / "best.pt", model, cfg, step, m, opt, scheduler, sampler, best)
        print(f"[val] step={step} loss={m['val_loss']:.6f} gates={gate_metrics(model)}", flush=True)
    if start == 0:
        run_val(0)
    t0 = time.monotonic()
    for step in range(start + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        losses, accs = [], []
        for _ in range(tc["batch"]):
            loss, acc = task_loss(model, sampler.sample(), perf)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            (loss / tc["batch"]).backward()
            losses.append(loss.item())
            accs.append(acc)
        grad = gradient_metrics(model)
        if grad["branch_grad"] == 0 or grad["gate_grad"] == 0:
            raise AssertionError("Temporal branch or gates received zero gradients")
        norm = torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0), error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step % tc.get("log_every", 10) == 0:
            row = {"step": step, "loss": float(np.mean(losses)), "acc": float(np.mean(accs)),
                   "grad_norm": norm.item(), **grad, **gate_metrics(model),
                   **{f"lr_{g['name']}": g["lr"] for g in opt.param_groups},
                   "elapsed_s": time.monotonic() - t0,
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            append_csv(out / "train_log.csv", row)
            print(f"[train] {row}", flush=True)
        if step % tc["val_every"] == 0 or step == steps:
            run_val(step)
    print(f"[done] {cfg['name']} best={best}", flush=True)


if __name__ == "__main__":
    main()
