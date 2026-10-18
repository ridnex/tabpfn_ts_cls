"""Train the patch encoder that replaces TabPFN-3 Stages 0-2 (Stage 3 ICL kept).

P0 warm start: encoder only, MSE to a teacher's Stage 2 output (random-filter
   Stage 0 + original TabPFN-3), so the encoder starts in Stage 3's language.
P1 frozen ICL: encoder only, PFN loss; Stage 3 + decoder frozen.
P2 polish: encoder + Stage 3 + label embedding + decoder, PFN loss.
Checkpoints are selected on fixed synthetic tasks only, never UCR.

    python -m tsfm.encoder_train --config configs/enc_P1.yaml [--resume] [--stop-at N]
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import yaml

from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.architectures.tabpfn_v3 import TabPFNV3

from tsfm.amp import amp_dtype
from tsfm.data.common import DataConfig
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_finetuned, load_tspfn
from tsfm.stage0_train import EMA, append_csv, validate
from tsfm.train import lr_lambda, task_loss

ROOT = Path(__file__).resolve().parents[2]
ICL_PREFIXES = ("icl_blocks.", "icl_y_encoder.", "output_norm.", "many_class_decoder.")


def configure_phase(model, phase: str, tc: dict) -> list[dict]:
    """Set requires_grad per phase; return AdamW param groups."""
    groups = {"encoder": [], "icl": []}
    for name, p in model.named_parameters():
        if name.startswith("encoder.") and not name.endswith("rope.freqs"):
            key = "encoder"
        elif phase == "P2" and name.startswith(ICL_PREFIXES):
            key = "icl"
        else:
            key = None
        p.requires_grad_(key is not None)
        if key:
            groups[key].append(p)
    lr = {"encoder": tc["lr_encoder"], "icl": tc.get("lr_icl", 0.0)}
    return [{"params": ps, "lr": lr[k], "name": k, "weight_decay": tc.get("weight_decay", 0.01)}
            for k, ps in groups.items() if ps]


def teacher_target(teacher, x, y_train):
    """Teacher's Stage 2 output (B, R, 4, E): Stage 0 features -> TabPFN-3 Stages 1-2.

    Uses the real train labels (Stage 1 is target-aware); the label-free encoder
    can only match the label-independent part, which is enough for a warm start.
    """
    feats = teacher.stage0(x, len(y_train))
    out, _, _ = TabPFNV3._stages_0_to_2(
        teacher, feats, y_train, performance_options=PerformanceOptions(use_chunkwise_inference=True),
        return_inducing_hidden=False, kv_cache=None, x_is_test_only=False)
    return out


def distill_loss(model, teacher, task, recompute):
    x = torch.cat([task.x_train, task.x_test])[:, None, :]
    n = len(task.y_train)
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()):
        target = teacher_target(teacher, x, task.y_train.float()).float()
    with torch.autocast("cuda", dtype=amp_dtype()):
        pred = model.encoder(x, n, recompute=recompute)
    return F.mse_loss(pred.float(), target)


@torch.no_grad()
def val_mse(model, teacher, sampler, n, seed) -> float:
    model.eval()
    vals = [distill_loss(model, teacher, t, False).item() for t in sampler.fixed_set(n, seed)]
    model.train()
    return float(np.mean(vals))


def save(path: Path, model, cfg, step, metrics, *, opt=None, sched=None, sampler=None,
         ema=None, best=None, scaler=None) -> None:
    state = {"model": model.state_dict(), "encoder": model.encoder_cfg, "stage0": None,
             "stage1b": None, "base_ckpt": cfg.get("base_ckpt", DEFAULT_BASE_CKPT),
             "config": cfg, "step": step, "metrics": metrics, "best": best}
    if opt is not None:  # full training state for resume
        state.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                     ema=ema.shadow, sampler_rng=sampler.rng.g.get_state(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     scaler=scaler.state_dict() if scaler is not None else None)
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
    tc, phase = cfg["train"], cfg["phase"]
    seed = tc.get("seed", 0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"{out}/last.pt exists: use --resume")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    model = load_tspfn(None, cfg.get("base_ckpt", DEFAULT_BASE_CKPT), encoder=cfg["encoder"])
    state = None
    if args.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError("resume config differs from checkpoint config")
        model.load_state_dict(state["model"])
    elif cfg.get("init"):
        init = torch.load(ROOT / cfg["init"], map_location="cpu", weights_only=False)
        model.load_state_dict(init["model"])  # previous phase best = EMA weights
        print(f"[init] {cfg['init']} (step {init['step']})", flush=True)
        del init
    model.cuda().train()
    teacher = None
    if phase == "P0":
        teacher = load_finetuned(ROOT / cfg["teacher"]).cuda().eval()
        for q in teacher.parameters():
            q.requires_grad_(False)

    opt = torch.optim.AdamW(configure_phase(model, phase, tc))
    params = [q for g in opt.param_groups for q in g["params"]]
    enc_params = [q for g in opt.param_groups if g["name"] == "encoder" for q in g["params"]]
    print(f"[model] phase={phase} trainable={sum(q.numel() for q in params):,}", flush=True)
    steps = tc["steps"]
    warmup = max(1, int(tc.get("warmup_frac", 0.05) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps, warmup))
    ema = EMA(model, tc.get("ema", 0.999))
    # fp16 (V100) needs loss scaling; bf16 (A100) does not.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype() == torch.float16)
    print(f"[amp] {amp_dtype()}  grad scaler={scaler.is_enabled()}  gpu={torch.cuda.get_device_name(0)}",
          flush=True)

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
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        best, start = state["best"], state["step"]
        print(f"[resume] from step {start}, best {best:.4f}", flush=True)
        del state

    def full_save(step, m):
        save(out / "last.pt", model, cfg, step, m, opt=opt, sched=sched, sampler=sampler,
             ema=ema, best=best, scaler=scaler)

    def run_val(step):
        nonlocal best
        ema.swap(model)  # validate with EMA weights
        m = validate(model, val_sampler, tc["val_size"], tc.get("val_seed", 12345))
        if phase == "P0":
            m["val_mse"] = val_mse(model, teacher, val_sampler, tc["val_size"], tc.get("val_seed", 12345))
        m["step"] = step
        score = m["val_mse"] if phase == "P0" else m["val_loss"]
        if score < best:
            best = score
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
        losses, accs = [], []
        for _ in range(tc["batch"]):
            task = sampler.sample()
            if phase == "P0":
                loss, acc = distill_loss(model, teacher, task, True), float("nan")
            else:
                loss, acc = task_loss(model, task, perf)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            scaler.scale(loss / tc["batch"]).backward()
            losses.append(loss.item())
            accs.append(acc)
        if step == start + 1:
            bad = [n for n, q in frozen if q.grad is not None]
            assert not bad, f"frozen params got gradients: {bad[:3]}"
        scaler.unscale_(opt)
        enc_gnorm = torch.norm(torch.stack([q.grad.norm() for q in enc_params if q.grad is not None])).item()
        # With fp16 an overflow step has inf grads: GradScaler skips it and lowers the scale.
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0),
                                               error_if_nonfinite=not scaler.is_enabled()).item()
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(model, step)

        if step % tc.get("log_every", 50) == 0:
            el = time.monotonic() - t0
            row = {"step": step, "loss": float(np.mean(losses)), "acc": float(np.nanmean(accs))
                   if phase != "P0" else float("nan"), "grad_norm": gnorm, "enc_grad_norm": enc_gnorm,
                   "elapsed_s": round(el, 1), "s_per_step": round(el / (step - start), 3),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   "scale": scaler.get_scale() if scaler.is_enabled() else 1.0,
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

    print(f"[done] best={best:.4f} -> {out / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
