"""Finetune TabPFN-3 + Stage 1b on synthetic TS classification data.

Phase A: only Stage 1b trains, TabPFN-3 frozen.
Phase B: everything trains (init from phase A's best checkpoint).
Checkpoints are selected on a fixed synthetic validation set, never on UCR.

    python -m tsfm.train --config configs/phaseA.yaml
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
import yaml

from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.errors import is_oom_error

from tsfm.amp import amp_dtype
from tsfm.data.common import DataConfig, Task
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_tspfn

ROOT = Path(__file__).resolve().parents[2]


def task_loss(model, task: Task, perf: PerformanceOptions) -> tuple[torch.Tensor, float]:
    """PFN loss: train rows are context, cross-entropy on test rows."""
    x = torch.cat([task.x_train, task.x_test])[:, None, :]  # (R, 1, L)
    y = task.y_train.float()
    with torch.autocast("cuda", dtype=amp_dtype()):
        logits = model(x, y, performance_options=perf)  # (M, 1, max_classes)
    logits = logits[:, 0, : task.n_classes].float()
    loss = F.cross_entropy(logits, task.y_test)
    acc = (logits.argmax(1) == task.y_test).float().mean().item()
    return loss, acc


@torch.no_grad()
def validate(model, sampler: TaskSampler, n: int, seed: int) -> dict[str, float]:
    model.eval()
    perf = PerformanceOptions(use_chunkwise_inference=True)
    losses, accs, per_gen = [], [], {}
    for task in sampler.fixed_set(n, seed):
        loss, acc = task_loss(model, task, perf)
        losses.append(loss.item())
        accs.append(acc)
        per_gen.setdefault(task.generator, []).append(acc)
    model.train()
    out = {"val_loss": sum(losses) / n, "val_acc": sum(accs) / n}
    out.update({f"val_acc_{g}": sum(v) / len(v) for g, v in sorted(per_gen.items())})
    return out


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))  # cosine to 10%


def save(path: Path, model, cfg: dict, step: int, metrics: dict) -> None:
    torch.save({
        "model": model.state_dict(),
        "stage1b": model.stage1b_cfg,
        "base_ckpt": cfg.get("base_ckpt", DEFAULT_BASE_CKPT),
        "config": cfg, "step": step, "metrics": metrics,
    }, path)


class CsvLog:
    def __init__(self, path: Path):
        self.path = path
        self.fields: list[str] | None = None

    def write(self, row: dict) -> None:
        new = self.fields is None
        if new:
            self.fields = list(row)
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new and f.tell() == 0:
                w.writeheader()
            w.writerow(row)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]

    torch.manual_seed(tc.get("seed", 0))
    device = torch.device("cuda")
    out_dir = ROOT / "runs" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    # ---- model ----
    s1b = dict(cfg["stage1b"])
    enabled = s1b.pop("enabled", True)
    model = load_tspfn(s1b if enabled else None, cfg.get("base_ckpt", DEFAULT_BASE_CKPT))
    if cfg.get("init"):
        state = torch.load(ROOT / cfg["init"], map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        print(f"[init] {cfg['init']} (step {state['step']})", flush=True)
    model.to(device).train()

    if cfg["phase"] == "A":
        assert enabled, "phase A trains Stage 1b only, so it must be enabled"
        for name, prm in model.named_parameters():
            prm.requires_grad = name.startswith("stage1b.")
    params = [prm for prm in model.parameters() if prm.requires_grad]
    print(f"[model] trainable {sum(x.numel() for x in params) / 1e6:.2f}M / "
          f"{sum(x.numel() for x in model.parameters()) / 1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.01))
    steps = tc["steps"]
    warmup = max(1, int(tc.get("warmup_frac", 0.05) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps, warmup))

    # ---- data ----
    dc = DataConfig(**cfg.get("data", {}))
    sampler = TaskSampler(dc, device, seed=tc.get("seed", 0))
    val_sampler = TaskSampler(dc, device)

    perf = PerformanceOptions(force_recompute_layer=tc.get("grad_ckpt", True))
    log = CsvLog(out_dir / "train_log.csv")
    val_log = CsvLog(out_dir / "val_log.csv")
    batch = tc["batch"]
    best = float("inf")

    def run_val(step: int) -> None:
        nonlocal best
        m = validate(model, val_sampler, tc["val_size"], tc.get("val_seed", 12345))
        m["step"] = step
        val_log.write(m)
        print(f"[val] step {step}  " + "  ".join(
            f"{k}={v:.4f}" for k, v in m.items() if k != "step"), flush=True)
        save(out_dir / "last.pt", model, cfg, step, m)
        if m["val_loss"] < best:
            best = m["val_loss"]
            save(out_dir / "best.pt", model, cfg, step, m)

    run_val(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        tot_loss, tot_acc, n_ok, n_oom, cells = 0.0, 0.0, 0, 0, 0
        for _ in range(batch):
            task = sampler.sample()
            try:
                loss, acc = task_loss(model, task, perf)
                (loss / batch).backward()
            except RuntimeError as e:
                if not is_oom_error(e):
                    raise
                n_oom += 1
                torch.cuda.empty_cache()
                continue
            tot_loss += loss.item()
            tot_acc += acc
            n_ok += 1
            cells += (len(task.y_train) + len(task.y_test)) * task.x_train.shape[1]
        if n_ok == 0:
            continue
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0)).item()
        if math.isfinite(gnorm):
            opt.step()
        sched.step()

        if step % tc.get("log_every", 10) == 0:
            row = {
                "step": step, "loss": tot_loss / n_ok, "acc": tot_acc / n_ok,
                "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "oom": n_oom,
                "cells": cells, "elapsed_s": round(time.time() - t0, 1),
                "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            }
            log.write(row)
            print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items()), flush=True)
        if step % tc["val_every"] == 0 or step == steps:
            run_val(step)

    print(f"[done] best val_loss={best:.4f} -> {out_dir / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
