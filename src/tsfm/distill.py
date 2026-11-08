"""Distil TabPFN-3 (teacher, frozen) into a hybrid student (src/tsfm/model/hybrid.py).

Data: synthetic wide tables (src/tsfm/data/tables.py), 50% TabICL prior (widened) + 50% our
series -> NaN -> interval features; tasks where the teacher learns nothing are mostly dropped. Each table goes through the official TabPFNClassifier (teacher);
hooks capture its model input, Stage 2 output and logits. The student (teacher weights, hybrid
attention: v1 Stage 2 block-local, v2 Stage 2 inducing + Stage 3 linear layers, v3 = v2 + 64
Stage 1 inducing points) trains Stage 2, the attention of its linear Stage 3 layers and (v3)
the Stage 1 attention (see `trainable`); v4 = attention-free "mlp" Stage 1 (init from the fit check,
`s1.init`) + original Stage 2 (trained at `lr_s2`) + v2 Stage 3. Loss:

    loss = w_mse * MSE(student CLS, teacher CLS) / var(teacher CLS) + w_kl * KL(teacher || student)
           + w_at * attention transfer (linear vs softmax output in each linear layer, v2)
           + w_s1 * MSE(mlp Stage 1, teacher Stage 1) / var on s1_rows x s1_cols sampled cells (v4)
           + w_ce * label cross-entropy on the test rows (v4 Phase 2)
v4 Phase 2 (`init_ckpt` = Phase 1 best.ckpt, `s1.meta`, `train.only_s1`): only the mlp Stage 1
trains (metadata vectors at lr_new, the rest at lr_s1), with column metadata of ts tasks
(data.meta, Captured.meta -> model.tsfm_meta); `select: ce` = best / early stopping on val CE.

Precision: `amp_dtype` bfloat16 / float16 (with a GradScaler) under autocast, or `amp: false`.
Early stopping (optional): stop once val KL has not improved by `es_rel` (relative) for
`patience_vals` validations, after `min_train_h`; the reason goes to runs/<name>/STOP_REASON.

Schedule: warm-up over steps, then cosine to 10% over `max_train_h` of training time (data
waiting and validation excluded); the run ends on that budget (or `steps`).
Validation: fixed captured tasks (cached in runs/<name>/val_set.pt), EMA weights; best = lowest
val KL. Student checkpoints in TabPFN format: best.ckpt, probe.ckpt (first val after
probe_after_s of training, for the real-data gate), final.ckpt, and with `snapshot_h` the EMA
weights every snapshot_h hours of training (snap_<h>h.ckpt, written at the next validation).

    python -m tsfm.distill --config configs/distill_s2.yaml [--resume] [--stop-at N]
"""
from __future__ import annotations

import argparse
import os
import queue
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F  # noqa: N812
import yaml
from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.model_loading import load_model

from tsfm.data.tables import Captured, TableConfig, TableSampler, sample_captured
from tsfm.model.hybrid import DEFAULT_BASE_CKPT, pop_transfer, s1_sample, save_student, set_hybrid
from tsfm.stage0_train import EMA, append_csv

ROOT = Path(__file__).resolve().parents[2]


def load_student(cfg: dict):
    model, *_ = load_model(path=Path(cfg.get("base_ckpt", DEFAULT_BASE_CKPT)))
    set_hybrid(model, cfg["hybrid"], transfer=cfg["train"].get("w_at", 0) > 0)
    if cfg.get("init_ckpt"):  # a student checkpoint (teacher keys + tsfm_extra); new weights stay fresh
        ck = torch.load(ROOT / cfg["init_ckpt"], map_location="cpu", weights_only=False)
        sd = {**{k: v for k, v in ck["state_dict"].items() if "criterion." not in k}, **ck["tsfm_extra"]}
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, f"init_ckpt: unknown weights {res.unexpected_keys[:5]}"
        # only modules new in this phase may be missing (metadata, Stage 1 attention, linear Stage 3)
        new = (".meta.", ".attn.", "tsfm_phi_")
        assert all(any(n in k for n in new) for k in res.missing_keys), f"init_ckpt lacks {res.missing_keys[:5]}"
    init = (cfg["hybrid"].get("s1") or {}).get("init")
    if init:  # "<mlps.pt>:<name>" from scripts/s1_fit_check.py
        path, name = init.rsplit(":", 1)
        res = model.feature_distribution_embedder.tsfm_mlp.load_state_dict(torch.load(ROOT / path)[name],
                                                                           strict=False)
        # fit-check MLPs have no metadata vectors / attention: those stay fresh, nothing else may miss
        assert not res.unexpected_keys, f"s1.init: unknown weights {res.unexpected_keys[:5]}"
        assert all(k.startswith(("meta.", "attn.")) for k in res.missing_keys), f"s1.init lacks {res.missing_keys[:5]}"
    if cfg.get("s3_init"):  # v5 Phase 3: linear Stage 3 layers (attention + feature maps) of another student
        s3 = cfg["hybrid"]["s3"]
        ck = torch.load(ROOT / cfg["s3_init"], map_location="cpu", weights_only=False)
        src_s3 = (ck.get("tsfm_hybrid") or {}).get("s3") or {}
        assert src_s3.get("full_layers") == s3["full_layers"] and src_s3.get("feat") == s3["feat"], \
            f"s3_init: Stage 3 layout {src_s3} != {s3}"
        lin = [f"icl_blocks.{i}.icl_attention." for i in range(len(model.icl_blocks)) if i not in s3["full_layers"]]
        sd = {k: v for k, v in {**ck["state_dict"], **ck["tsfm_extra"]}.items() if k.startswith(tuple(lin))}
        own = model.state_dict()
        assert sd and all(k in own for k in sd), "s3_init: no / unknown linear Stage 3 weights"
        model.load_state_dict(sd, strict=False)
        print(f"[s3_init] {len(sd)} linear Stage 3 tensors from {cfg['s3_init']}", flush=True)
    return model


FAST = ("tsfm_inducing", "tsfm_phi_", "tsfm_mlp.")  # new weights: own learning rate (`lr_new`)


def trainable(name: str, cfg: dict) -> bool:
    """Stage 2 (all but RoPE), in the linear Stage 3 layers the attention projections
    and feature maps (not the softmax scaling MLP), and with a Stage 1 hybrid the Stage 1
    attention and new inducing points (v3, not the MLPs / norms) or the whole mlp Stage 1 (v4,
    the teacher blocks stay frozen: they give the Stage 1 target)."""
    s1 = cfg["hybrid"].get("s1")
    if cfg["train"].get("only_s1"):  # v4 Phase 2
        return name.startswith("feature_distribution_embedder.tsfm_mlp.")
    if s1 and name.startswith("feature_distribution_embedder."):
        if s1["kind"] == "mlp":
            return name.startswith("feature_distribution_embedder.tsfm_mlp.")
        return name.startswith("feature_distribution_embedder.layers.") and (
            name.endswith(".tsfm_ind1") or ".attn." in name)
    if name.startswith("column_aggregator."):
        return not name.endswith("rope.freqs")
    s3 = cfg["hybrid"].get("s3")
    if s3 and name.startswith("icl_blocks."):
        i, rest = name.split(".")[1], name.split(".", 2)[2]
        return int(i) not in s3["full_layers"] and rest.startswith("icl_attention.") \
            and "softmax_scaling_layer" not in rest
    return False


def to_device(c: Captured, device) -> Captured:
    mv = lambda t: t.to(device, non_blocking=True) if torch.is_tensor(t) else t  # noqa: E731
    return Captured(mv(c.x), mv(c.y), {k: mv(v) for k, v in c.kwargs.items()}, mv(c.cls),
                    mv(c.logits), c.n_classes, c.kind, c.y_test, c.proba,
                    mv(getattr(c, "y_test_model", None)), mv(getattr(c, "meta", None)))


def distill_loss(student, c: Captured, perf, tc: dict) -> tuple[torch.Tensor, dict]:
    store = []  # Stage 2 runs once per row chunk on the chunked inference path
    pop_transfer(student)  # drop entries left by the checkpoint recompute of the last backward
    h = student.column_aggregator.register_forward_hook(lambda m, a, o: store.append(o))
    meta = getattr(c, "meta", None)
    student.tsfm_meta = None if meta is None else meta[None]  # read by the mlp Stage 1 (Phase 2)
    try:
        dt = getattr(torch, tc.get("amp_dtype", "bfloat16"))
        with torch.autocast("cuda", dtype=dt, enabled=tc.get("amp", True)):
            out = student(c.x, c.y, performance_options=perf, **c.kwargs)
            s1 = None
            if tc.get("w_s1", 0) > 0:
                e, t, st = s1_sample(student, c.x, c.y, tc.get("s1_rows", 128), tc.get("s1_cols", 128))
                pred = student.feature_distribution_embedder.tsfm_mlp(e, st).float()
                s1 = ((pred - t.float()) ** 2).mean() / t.float().var().clamp_min(1e-6)
    finally:
        h.remove()
        student.tsfm_meta = None
    at = pop_transfer(student)  # None in no-grad passes (validation) or without Stage 3 hybrid
    s_cls, t_cls = torch.cat(store, 1).float(), c.cls.float()
    mse = ((s_cls - t_cls) ** 2).mean() / t_cls.var().clamp_min(1e-6)
    k = c.n_classes
    s_lp = F.log_softmax(out[..., :k].float().reshape(-1, k), -1)
    t_lp = F.log_softmax(c.logits[..., :k].float().reshape(-1, k), -1)
    t_p = t_lp.exp()
    kl = torch.where(t_p > 0, t_p * (t_lp - s_lp), torch.zeros_like(t_p)).sum(-1).mean()  # 0 log 0 = 0
    loss = tc.get("w_mse", 1.0) * mse + tc.get("w_kl", 1.0) * kl
    if at is not None:
        loss = loss + tc.get("w_at", 0.0) * at
    if s1 is not None:
        loss = loss + tc["w_s1"] * s1
    ce = None
    yt = getattr(c, "y_test_model", None)
    if yt is not None:
        ce = F.nll_loss(s_lp, yt.reshape(-1).long())
        if tc.get("w_ce", 0) > 0:
            loss = loss + tc["w_ce"] * ce
    agree = (s_lp.argmax(-1) == t_lp.argmax(-1)).float().mean()
    diag = {"student_out_finite": bool(torch.isfinite(out[..., :k]).all()),
            "student_cls_finite": bool(torch.isfinite(s_cls).all()),
            "teacher_logits_finite": bool(torch.isfinite(c.logits[..., :k]).all()),
            "teacher_cls_finite": bool(torch.isfinite(t_cls).all())}
    return loss, {"mse": mse.item(), "kl": kl.item(), "agree": agree.item(),
                  "at": float("nan") if at is None else at.item(),
                  "s1": float("nan") if s1 is None else s1.item(),
                  "ce": float("nan") if ce is None else ce.item(), "diag": diag}


def _worker(cfg: TableConfig, seed: int, q, stop) -> None:
    """Producer process: sample tables, run the teacher (same GPU), send captured tasks (CPU)."""
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    threadpool_limits(1)  # one CPU thread per worker (numpy / sklearn / xgboost)
    sampler = TableSampler(cfg, "cuda", seed)
    i = 0
    while not stop.is_set():
        try:
            c, n = sample_captured(sampler, seed=seed * 1_000_003 + i)
            item = (to_device(c, "cpu"), n)
        except Exception as e:  # noqa: BLE001  re-raised in the trainer
            q.put(RuntimeError(f"data worker (seed {seed}) failed: {type(e).__name__}: {e}"))
            return
        i += n
        while not stop.is_set():
            try:
                q.put(item, timeout=1)
                break
            except queue.Full:
                continue


class Prefetch:
    """`workers` producer processes (spawn) feeding one queue of captured tasks.
    DISTILL_WORKER_GPU=<i>: the workers run on the i-th visible GPU (the trainer keeps GPU 0)."""

    def __init__(self, cfg: TableConfig, seed: int, workers: int, size: int):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=size)
        self.stop = ctx.Event()
        self.passes = self.kept = 0  # teacher passes vs tasks kept by the informative filter
        self.procs = [ctx.Process(target=_worker, args=(cfg, seed * 100 + w, self.q, self.stop),
                                  daemon=True) for w in range(workers)]
        env = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = os.environ.get("DISTILL_WORKER_GPU")
        if gpu is not None:  # spawned children read the environment at start
            vis = (env or ",".join(map(str, range(torch.cuda.device_count())))).split(",")
            os.environ["CUDA_VISIBLE_DEVICES"] = vis[int(gpu)]
        try:
            for pr in self.procs:
                pr.start()
        finally:
            if gpu is not None:
                if env is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES")
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = env

    def get(self) -> Captured:
        item = self.q.get()
        if isinstance(item, Exception):
            self.close()
            raise item
        c, n = item
        self.passes += n
        self.kept += 1
        return c

    def close(self) -> None:
        self.stop.set()
        for pr in self.procs:  # drain so blocked producers can see the stop flag
            t0 = time.monotonic()
            while pr.is_alive() and time.monotonic() - t0 < 30:
                try:
                    self.q.get(timeout=0.5)
                except queue.Empty:
                    pass
                except Exception:  # item from an already exited producer (its shared fds are gone)
                    pass
            if pr.is_alive():
                pr.terminate()
            pr.join(5)


def build_val(path: Path, cfg: TableConfig, n: int, seed: int, workers: int) -> list[Captured]:
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    pre = Prefetch(cfg, seed, workers, 2 * workers)
    try:
        out = [pre.get() for _ in range(n)]
    finally:
        pre.close()
    torch.save(out, path)
    return out


@torch.no_grad()
def validate(student, val: list[Captured], tc: dict) -> dict:
    perf = PerformanceOptions()
    rows: dict[str, list] = {}
    for c in val:
        _, m = distill_loss(student, to_device(c, "cuda"), perf, tc)
        rows.setdefault(c.kind.split(":")[0], []).append(m)
    allm = [m for ms in rows.values() for m in ms]
    out = {f"val_{k}": float(np.nanmean([m[k] for m in allm])) for k in ("mse", "kl", "agree", "s1", "ce")}
    out["val_nonfinite"] = int(sum(not np.isfinite(m["kl"] + m["mse"]) for m in allm))
    for kind, ms in sorted(rows.items()):
        out.update({f"{kind}_{k}": float(np.nanmean([m[k] for m in ms])) for k in ("mse", "kl", "agree", "s1", "ce")})
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, default=None, help="exit after this step (resume test)")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    if os.environ.get("DISTILL_WORKERS"):  # throughput only (e.g. more workers on a second GPU)
        tc["workers"] = int(os.environ["DISTILL_WORKERS"])
    seed = tc.get("seed", 0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"{out}/last.pt exists: use --resume")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    student = load_student(cfg).cuda().eval()  # eval: inference behaviour, grads still on
    # v4: mlp Stage 1 at `lr_s1` (already fitted), Stage 2 at `lr_s2`; else in new / base
    groups = {"base": [], "new": [], "s1": [], "s2": []}
    for name, q in student.named_parameters():
        train = trainable(name, cfg)
        q.requires_grad_(train)
        if train:
            if "lr_s1" in tc and ".tsfm_mlp." in name and ".meta." not in name:
                g = "s1"
            elif any(f in name for f in FAST):
                g = "new"
            else:
                g = "s2" if "lr_s2" in tc and name.startswith("column_aggregator.") else "base"
            groups[g].append(q)
    params = [q for ps in groups.values() for q in ps]
    base_lr = {"base": tc["lr"], "new": tc.get("lr_new", tc["lr"]), "s1": tc.get("lr_s1", tc["lr"]),
               "s2": tc.get("lr_s2", tc["lr"])}
    opt = torch.optim.AdamW([{"params": ps, "lr": base_lr[g], "base_lr": base_lr[g], "name": g}
                             for g, ps in groups.items() if ps],
                            weight_decay=tc.get("weight_decay", 0.01))
    use_scaler = tc.get("amp", True) and tc.get("amp_dtype", "bfloat16") == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    steps = tc["steps"]  # cap; the run normally ends on the training-time budget
    budget_s = tc["max_train_h"] * 3600
    cos_s = tc.get("cos_h", tc["max_train_h"]) * 3600  # cosine horizon; extra budget beyond it at 10%
    warmup = tc.get("warmup_steps", 200)

    def set_lr(step: int, trained: float) -> float:
        """Linear warm-up over steps, then cosine to 10% over the training-time budget (or cos_h)."""
        if step < warmup:
            f = (step + 1) / warmup
        else:
            f = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, trained / cos_s)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        return tc["lr"] * f
    ema = EMA(student, tc.get("ema", 0.999))
    print(f"[model] hybrid={cfg['hybrid']} trainable={sum(q.numel() for q in params):,} "
          f"(new weights {sum(q.numel() for q in groups['new']):,})", flush=True)

    best, start, probe_done, trained_s = float("inf"), 0, False, 0.0
    es = {"best": float("inf"), "bad": 0}  # early stopping: best val KL by es_rel, vals since
    if args.resume and (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        speed_only = ("workers", "prefetch", "max_train_h", "cos_h")  # throughput / extending the budget
        strip = lambda c: {**c, "train": {k: v for k, v in c["train"].items() if k not in speed_only}}  # noqa: E731
        if strip(st["config"]) != strip(cfg):
            raise ValueError("resume config differs from checkpoint config")
        student.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        for n, s in st["ema"].items():
            ema.shadow[n].copy_(s)
        best, start, probe_done, trained_s = st["best"], st["step"], st["probe_done"], st["trained_s"]
        es = st.get("es", es)
        if "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        print(f"[resume] from step {start}, best val_kl {best:.5f}, trained {trained_s / 3600:.2f} h",
              flush=True)
        del st

    vcfg = TableConfig(**{**cfg.get("data", {}), **cfg.get("val_data", {})})
    t_val = time.monotonic()
    val = build_val(out / "val_set.pt", vcfg, tc["val_size"], tc.get("val_seed", 12345),
                    tc.get("workers", 4))
    print(f"[val] {len(val)} fixed tasks ({time.monotonic() - t_val:.0f} s)", flush=True)

    def full_save(step, m):
        tmp = out / "last.tmp"
        torch.save({"model": student.state_dict(), "optimizer": opt.state_dict(),
                    "ema": ema.shadow, "config": cfg,
                    "step": step, "metrics": m, "best": best, "probe_done": probe_done,
                    "trained_s": trained_s, "es": es, "scaler": scaler.state_dict()}, tmp)
        tmp.replace(out / "last.pt")

    def run_val(step):
        nonlocal best, probe_done
        ema.swap(student)  # validate / export EMA weights
        m = validate(student, val, tc)
        m.update(step=step, trained_h=round(trained_s / 3600, 3))
        sel = m[f"val_{tc.get('select', 'kl')}"]  # best / early stopping metric
        meta = {"step": step, "val_kl": m["val_kl"], f"val_{tc.get('select', 'kl')}": sel}
        if sel < best:
            best = sel
            save_student(student, out / "best.ckpt", extra=meta)
        if sel < es["best"] * (1 - tc.get("es_rel", 0.01)):
            es.update(best=sel, bad=0)
        elif step > 0:
            es["bad"] += 1
        k = int(trained_s // (tc["snapshot_h"] * 3600)) if tc.get("snapshot_h") else 0
        snap = out / f"snap_{k * tc.get('snapshot_h', 0):g}h.ckpt"
        if k > 0 and not snap.exists():
            save_student(student, snap, extra=meta)
            print(f"[snapshot] wrote {snap.name} at step {step}", flush=True)
        if not probe_done and trained_s >= tc.get("probe_after_s", 7200):
            save_student(student, out / "probe.ckpt", extra=meta)
            probe_done = True
            print(f"[probe] wrote probe.ckpt at step {step}", flush=True)
        ema.swap(student)
        append_csv(out / "val_log.csv", m)
        full_save(step, m)
        print(f"[val] step {step}  " + "  ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                                                  for k, v in m.items() if k != "step"), flush=True)

    if start == 0:
        run_val(0)  # step 0 = hybrid with teacher weights, no training (zero-shot)
    dcfg = TableConfig(**cfg.get("data", {}))
    pre = Prefetch(dcfg, seed + 1000 * start + 1, tc.get("workers", 4), tc.get("prefetch", 12))
    perf = PerformanceOptions(force_recompute_layer=True)
    frozen = [(n, q) for n, q in student.named_parameters() if not q.requires_grad]
    t0 = time.monotonic()
    wait = 0.0
    seen = skipped = 0
    step = start
    while step < steps and trained_s < budget_s:
        step += 1
        ts = time.monotonic()
        lr = set_lr(step, trained_s)
        opt.zero_grad(set_to_none=True)
        ms, cells = [], 0
        for _ in range(tc["batch"]):
            tw = time.monotonic()
            c = to_device(pre.get(), "cuda")
            wait += time.monotonic() - tw
            seen += 1
            try:
                loss, m = distill_loss(student, c, perf, tc)
                if torch.isfinite(loss):
                    scaler.scale(loss / tc["batch"]).backward()
            except torch.OutOfMemoryError:  # too big for the GPU: drop this step, keep training
                shape = tuple(c.x.shape)
                loss = m = c = None
                opt.zero_grad(set_to_none=True)
                pop_transfer(student)
                torch.cuda.empty_cache()
                skipped += 1
                ms = []
                print(f"[oom] step {step}: task x={shape} does not fit, step skipped "
                      f"({skipped}/{seen} tasks skipped)", flush=True)
                if skipped > max(5, 0.02 * seen):
                    raise
                break
            if not torch.isfinite(loss):  # skip the task, keep it for debugging
                skipped += 1
                info = dict(step=step, kind=c.kind, shape=tuple(c.x.shape), **m["diag"],
                            x_nan=float(torch.isnan(c.x).float().mean()),
                            x_absmax=float(torch.nan_to_num(c.x).abs().max()))
                print(f"[skip] nonfinite loss: {info}", flush=True)
                if skipped <= 3:
                    torch.save({"info": info, "task": to_device(c, "cpu")}, out / f"bad_task_{skipped}.pt")
                if skipped > max(5, 0.02 * seen):
                    raise FloatingPointError(f"{skipped}/{seen} tasks with nonfinite loss")
                continue
            ms.append(m)
            cells += c.x.shape[0] * c.x.shape[-1]
        gnorm = float("nan")
        if ms:  # else every task of this batch was skipped: no update this step
            if step == start + 1:
                bad = [n for n, q in frozen if q.grad is not None]
                assert not bad, f"frozen params got gradients: {bad[:3]}"
                got = [n for n, q in student.named_parameters() if q.requires_grad and q.grad is not None]
                assert got, "no trainable parameter got a gradient"
                nograd = [n for n, q in student.named_parameters() if q.requires_grad and q.grad is None]
                if nograd:
                    print(f"[warn] trainable params without gradient: {nograd[:5]}", flush=True)
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0),
                                                   error_if_nonfinite=not use_scaler).item()
            scaler.step(opt)  # skipped by the scaler on inf / nan gradients (fp16)
            scaler.update()
            ema.update(student, step)
        trained_s += time.monotonic() - ts

        if step % tc.get("log_every", 10) == 0:
            el = time.monotonic() - t0
            row = {"step": step, **{k: float(np.mean([m[k] for m in ms])) if ms else float("nan")
                                    for k in ("mse", "kl", "agree", "at", "s1", "ce")},
                   "grad_norm": gnorm, "cells": cells, "lr": lr, "trained_h": round(trained_s / 3600, 3),
                   "s_per_step": round(el / (step - start), 3), "data_wait_s": round(wait, 1),
                   "keep_rate": round(pre.kept / max(1, pre.passes), 3), "skipped": skipped,
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   "scale": scaler.get_scale() if use_scaler else 1.0}
            append_csv(out / "train_log.csv", row)
            print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items()), flush=True)
        last = step == steps or trained_s >= budget_s
        if step % tc["val_every"] == 0 or last:
            run_val(step)
            if (tc.get("patience_vals") and es["bad"] >= tc["patience_vals"]
                    and trained_s >= tc.get("min_train_h", 0) * 3600):
                why = (f"early stop at step {step}: val {tc.get('select', 'kl')} not {tc.get('es_rel', 0.01):.0%} below "
                       f"{es['best']:.5f} for {es['bad']} validations")
                (out / "STOP_REASON").write_text(why + "\n")
                print(f"[stop] {why}", flush=True)
                break
        elif args.stop_at == step:
            full_save(step, {})
        if args.stop_at == step:
            print(f"[stop] at step {step} (--stop-at)", flush=True)
            pre.close()
            return 0

    pre.close()
    if not (out / "STOP_REASON").exists():
        (out / "STOP_REASON").write_text(f"budget / steps reached at step {step}\n")
    ema.swap(student)
    save_student(student, out / "final.ckpt", extra={"step": step})
    ema.swap(student)
    print(f"[done] best val_{tc.get('select', 'kl')}={best:.5f} -> {out / 'best.ckpt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
