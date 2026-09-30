"""Finetune TabPFN-3 + Stage 0 on synthetic TS classification data.

Phase A: only the trainable Stage 0 filters train; TabPFN-3 frozen.
Phase B: everything trains except the frozen random filters (buffers).
EMA weights are used for validation and saved as best.pt; checkpoint
selection uses only fixed synthetic tasks, never UCR.

    python -m tsfm.stage0_train --config configs/stage0_512_A.yaml [--resume] [--stop-at N]
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tabpfn.architectures.interface import PerformanceOptions

from tsfm.data.common import DataConfig
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_tspfn
from tsfm.train import lr_lambda, task_loss

ROOT = Path(__file__).resolve().parents[2]
STAGE0_TRAINABLE = ("stage0.w_trainable", "stage0.b_trainable")


def configure_phase(model, phase: str, tc: dict) -> list[dict]:
    """Set requires_grad per phase; return AdamW param groups."""
    groups = {"stage0": [], "backbone": []}
    for name, p in model.named_parameters():
        if name in STAGE0_TRAINABLE:
            key = "stage0"
        elif phase == "B" and not name.endswith("rope.freqs"):  # fixed RoPE stays fixed
            key = "backbone"
        else:
            key = None
        p.requires_grad_(key is not None)
        if key:
            groups[key].append(p)
    lr = {"stage0": tc["lr_stage0"], "backbone": tc["lr_backbone"]}
    return [{"params": ps, "lr": lr[k], "name": k,
             "weight_decay": tc.get("weight_decay", 0.01)} for k, ps in groups.items() if ps]


class EMA:
    """Exponential moving average of the trainable parameters."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model, step: int) -> None:
        d = min(self.decay, (1 + step) / (10 + step))  # short warm-up
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach(), 1 - d)

    @torch.no_grad()
    def swap(self, model) -> None:
        """Exchange live and EMA weights (call twice to restore)."""
        params = dict(model.named_parameters())
        for n, s in self.shadow.items():
            tmp = params[n].detach().clone()
            params[n].copy_(s)
            s.copy_(tmp)


@torch.no_grad()
def validate(model, sampler, n: int, seed: int) -> dict:
    model.eval()
    perf = PerformanceOptions(use_chunkwise_inference=True)
    by_fam: dict[str, list] = {}
    for task in sampler.fixed_set(n, seed):
        loss, acc = task_loss(model, task, perf)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite validation loss")
        fam = task.generator.split("_")[0]  # sensitive_<kind> -> sensitive
        by_fam.setdefault(fam, []).append((loss.item(), acc))
    model.train()
    allv = [v for vs in by_fam.values() for v in vs]
    out = {"val_loss": float(np.mean([v[0] for v in allv])),
           "val_acc": float(np.mean([v[1] for v in allv]))}
    for fam, vs in sorted(by_fam.items()):
        out[f"acc_{fam}"] = float(np.mean([v[1] for v in vs]))
    return out


def append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    fields = list(row)
    if not new:
        with path.open() as f:
            fields = next(csv.reader(f))
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save(path: Path, model, cfg, step, metrics, *, opt=None, sched=None, sampler=None,
         ema=None, best=None) -> None:
    state = {"model": model.state_dict(), "stage0": model.stage0_cfg, "stage1b": None,
             "base_ckpt": cfg.get("base_ckpt", DEFAULT_BASE_CKPT), "config": cfg,
             "step": step, "metrics": metrics, "best": best}
    if opt is not None:  # full training state for resume
        state.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                     ema=ema.shadow, sampler_rng=sampler.rng.g.get_state(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     python_rng=random.getstate(), numpy_rng=np.random.get_state())
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, default=None, help="exit after this step (resume test)")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    seed = tc.get("seed", 0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"{out}/last.pt exists: use --resume")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    model = load_tspfn(None, cfg.get("base_ckpt", DEFAULT_BASE_CKPT), stage0=cfg["stage0"])
    state = None
    if args.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError("resume config differs from checkpoint config")
        model.load_state_dict(state["model"])
    elif cfg.get("init"):
        init = torch.load(ROOT / cfg["init"], map_location="cpu", weights_only=False)
        model.load_state_dict(init["model"])  # Phase A best = EMA weights
        print(f"[init] {cfg['init']} (step {init['step']})", flush=True)
        del init
    model.cuda().train()

    opt = torch.optim.AdamW(configure_phase(model, cfg["phase"], tc))
    params = [q for g in opt.param_groups for q in g["params"]]
    print(f"[model] phase={cfg['phase']} trainable={sum(q.numel() for q in params):,} "
          f"columns={model.stage0.n_columns}", flush=True)
    steps = tc["steps"]
    warmup = max(1, int(tc.get("warmup_frac", 0.05) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps, warmup))
    ema = EMA(model, tc.get("ema", 0.999))

    dc = DataConfig(**cfg["data"])
    sampler = TaskSampler(dc, "cuda", seed)
    val_sampler = TaskSampler(dc, "cuda")
    best, start = float("inf"), 0
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        for n, s in state["ema"].items():
            ema.shadow[n].copy_(s)
        sampler.rng.g.set_state(state["sampler_rng"].cpu())
        torch.set_rng_state(state["rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        best, start = state["best"], state["step"]
        print(f"[resume] from step {start}, best val_loss {best:.4f}", flush=True)
        del state

    def full_save(step, m):
        save(out / "last.pt", model, cfg, step, m, opt=opt, sched=sched, sampler=sampler,
             ema=ema, best=best)

    def run_val(step):
        nonlocal best
        ema.swap(model)  # validate with EMA weights
        m = validate(model, val_sampler, tc["val_size"], tc.get("val_seed", 12345))
        m["step"] = step
        if m["val_loss"] < best:
            best = m["val_loss"]
            save(out / "best.pt", model, cfg, step, m, best=best)  # EMA weights only
        ema.swap(model)
        append_csv(out / "val_log.csv", m)
        full_save(step, m)
        print(f"[val] step {step}  " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()
                                                  if k != "step"), flush=True)

    if start == 0:
        run_val(0)
    perf = PerformanceOptions(force_recompute_layer=True)
    frozen = [(n, q) for n, q in model.named_parameters() if not q.requires_grad]
    t0 = time.monotonic()
    for step in range(start + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        losses, accs, cells = [], [], 0
        for _ in range(tc["batch"]):
            task = sampler.sample()
            loss, acc = task_loss(model, task, perf)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            (loss / tc["batch"]).backward()
            losses.append(loss.item())
            accs.append(acc)
            cells += (len(task.y_train) + len(task.y_test)) * task.x_train.shape[1]
        if step == start + 1:
            bad = [n for n, q in frozen if q.grad is not None]
            assert not bad, f"frozen params got gradients: {bad[:3]}"
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0),
                                               error_if_nonfinite=True).item()
        opt.step()
        sched.step()
        ema.update(model, step)

        if step % tc.get("log_every", 10) == 0:
            el = time.monotonic() - t0
            row = {"step": step, "loss": float(np.mean(losses)), "acc": float(np.mean(accs)),
                   "grad_norm": gnorm, "cells": cells, "elapsed_s": round(el, 1),
                   "s_per_step": round(el / (step - start), 3),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   **{f"lr_{g['name']}": g["lr"] for g in opt.param_groups}}
            append_csv(out / "train_log.csv", row)
            print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items()), flush=True)
        if step % tc["val_every"] == 0 or step == steps:
            run_val(step)
        elif args.stop_at == step:
            full_save(step, {})
        if args.stop_at == step:
            print(f"[stop] at step {step} (--stop-at)", flush=True)
            return 0

    print(f"[done] best val_loss={best:.4f} -> {out / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
