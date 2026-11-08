"""Exact (no-training) speed-ups for TabPFN-3 Stage 2 (ColumnAggregator) -- benchmark.

Why: on A100 the S2 attention kernel is only ~29% of S2 time; RoPE is ~31% and glue/norm/proj
~30% (notes/report_interval_tabpfn_speed.md). `apply_rope` recomputes cos/sin on every call and
runs ~6 separate full-size elementwise kernels in fp32 (fp16 * fp32 cos -> fp32, cast back).
RoPE is used ONLY in S2, so patching it touches nothing else.

Variants (TabPFN-3 weights unchanged):
    orig          upstream code
    cache         cos/sin computed once per (seq len, device) and reused; same fp32 math
                  -> bit-identical to orig
    half          cached cos/sin in the input dtype (fp16 under autocast), math in fp16
                  -> fewer bytes, NOT bit-exact (fp16 rounding)
    rope_compile  cached cos/sin + torch.compile'd RoPE math (one fused kernel, fp32 inside)
    s2_compile    torch.compile of the whole ColumnAggregator.forward (fuses RoPE, norms,
                  residual adds, casts; SDPA stays the same kernel)
    orig2         orig again at the end (drift / order check)

Two parts:
    micro  real S2 inputs captured from a P19 run (first S2 call, first --micro-rows rows),
           each variant timed with CUDA events (warmup + median of --reps) under the same
           autocast state; output max |diff| vs orig
    e2e    interval method (K=512, base stats, NaN kept, all_features, --members members) on
           the Raindrop split; per variant: S2 time, model forward time, wall, AUROC/AUPRC,
           max |proba diff| vs orig. A small warmup fit per variant (compile cost) is not counted.
Rows -> results/bench_s2_fast.csv.

    python scripts/bench_s2_fast.py --selftest            # CPU: exactness of the RoPE variants
    sbatch scripts/bench_s2_fast.sbatch                   # V100, P19 split 1, 8 members
    sbatch --gres=gpu:a100:1 scripts/bench_s2_fast.sbatch
"""
from __future__ import annotations

import argparse
import csv
import os
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz",
       "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz",
       "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz"}
OUT = ROOT / "results" / "bench_s2_fast.csv"
FIELDS = ["timestamp", "part", "dataset", "variant", "n_train", "n_test", "members", "shape",
          "s2_s", "model_s", "wall_s", "warmup_s", "s2_speedup", "model_speedup", "wall_speedup",
          "max_abs_diff", "auroc", "auprc", "argmax_agree", "gpu", "host", "error"]
ALL_VARIANTS = ["orig", "cache", "half", "rope_compile", "s2_compile", "orig2"]

# ---------------------------------------------------------------------------------------------
# RoPE / S2 variants
# ---------------------------------------------------------------------------------------------
_CS: dict = {}  # (S, device, inv_freq ptr, len, interleaved, dtype) -> (cos, sin), shape (S, D)


def _cos_sin(S, inv_freq, interleaved, dtype=None):
    """Same arithmetic as upstream apply_rope (in inv_freq.dtype), cached; optional final cast."""
    import torch
    key = (S, inv_freq.device, inv_freq.data_ptr(), inv_freq.numel(), interleaved, dtype)
    cs = _CS.get(key)
    if cs is None:
        positions = torch.arange(S, device=inv_freq.device, dtype=inv_freq.dtype)
        freqs = positions[:, None] * inv_freq[None, :]
        cos, sin = freqs.cos(), freqs.sin()
        if interleaved:
            cos, sin = cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)
        else:
            cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        cs = _CS[key] = (cos, sin)
    return cs


def _rotate(t, interleaved):
    import torch
    if interleaved:
        return torch.stack((-t[..., 1::2], t[..., 0::2]), dim=-1).flatten(-2)
    half = t.shape[-1] // 2
    return torch.cat((-t[..., half:], t[..., :half]), dim=-1)


def _rope_math(t, cos, sin, interleaved: bool):
    """Upstream: (t * cos + rot(t) * sin).to(t.dtype), cos/sin fp32 -> fp32 math."""
    return (t * cos + _rotate(t, interleaved) * sin).to(t.dtype)


def rope_cache(t, inv_freq, *, interleaved=False):
    cos, sin = _cos_sin(t.shape[-2], inv_freq, interleaved)
    return _rope_math(t, cos, sin, interleaved)


def rope_half(t, inv_freq, *, interleaved=False):
    cos, sin = _cos_sin(t.shape[-2], inv_freq, interleaved, dtype=t.dtype)
    return t * cos + _rotate(t, interleaved) * sin


_ROPE_MATH_C = None


def rope_compiled(t, inv_freq, *, interleaved=False):
    global _ROPE_MATH_C
    import torch
    if _ROPE_MATH_C is None:
        _ROPE_MATH_C = torch.compile(_rope_math, dynamic=True)
    cos, sin = _cos_sin(t.shape[-2], inv_freq, interleaved)
    return _ROPE_MATH_C(t, cos, sin, interleaved)


ORIG: dict = {}
CUR: dict = {}  # "agg": ColumnAggregator.forward implementation currently dispatched to


def set_variant(name: str):
    """Install a variant (RoPE function + S2 forward). orig/orig2 restore upstream."""
    import torch
    from tabpfn.architectures import tabpfn_v3 as v3
    if not ORIG:
        ORIG["rope"] = v3.apply_rope
        ORIG["agg"] = v3.ColumnAggregator.forward
    v3.apply_rope = ORIG["rope"]
    CUR["agg"] = ORIG["agg"]
    if name in ("orig", "orig2"):
        return
    if name == "cache":
        v3.apply_rope = rope_cache
    elif name == "half":
        v3.apply_rope = rope_half
    elif name == "rope_compile":
        v3.apply_rope = rope_compiled
    elif name == "s2_compile":
        if "agg_c" not in ORIG:
            ORIG["agg_c"] = torch.compile(ORIG["agg"], dynamic=True)
        CUR["agg"] = ORIG["agg_c"]
    else:
        raise ValueError(name)


# ---------------------------------------------------------------------------------------------
# timers + capture
# ---------------------------------------------------------------------------------------------
T = {"s2": 0.0, "model": 0.0}
CAP: dict = {"on": False, "rows": 4096}  # capture first S2 call: self, x, kwargs, autocast state


def _sync():
    import torch
    torch.cuda.synchronize()


def install():
    from tabpfn.architectures import tabpfn_v3 as v3
    import torch

    def s2_dispatch(self, *a, **kw):
        # upstream calls column_aggregator(x_BRiCE=..., ...) by keyword
        if "x_BRiCE" in kw:
            x = kw.pop("x_BRiCE")
        else:
            x, a = a[0], a[1:]
        if CAP["on"] and "x" not in CAP:
            CAP.update(mod=self, x=x[:, :CAP["rows"]].clone(), a=a, kw=dict(kw),
                       ac=torch.is_autocast_enabled("cuda"),
                       ac_dtype=torch.get_autocast_dtype("cuda"),
                       full_shape=tuple(x.shape))
        _sync()
        t0 = time.perf_counter()
        try:
            return CUR["agg"](self, x, *a, **kw)
        finally:
            _sync()
            T["s2"] += time.perf_counter() - t0

    orig_model = v3.TabPFNV3.forward

    def model_timed(self, *a, **kw):
        _sync()
        t0 = time.perf_counter()
        try:
            return orig_model(self, *a, **kw)
        finally:
            _sync()
            T["model"] += time.perf_counter() - t0

    set_variant("orig")  # records the upstream functions before the class method is replaced
    v3.ColumnAggregator.forward = s2_dispatch
    v3.TabPFNV3.forward = model_timed


# ---------------------------------------------------------------------------------------------
# workloads
# ---------------------------------------------------------------------------------------------
def load(ds, split):
    from eval_pyr import nan_pool
    d = np.load(NPZ[ds])
    tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    P = nan_pool(X, 2048)
    has_s = S.shape[1] > 0
    return P[tr], y[tr], P[te], y[te], (S[tr] if has_s else None), (S[te] if has_s else None)


def features(Ptr, Pte, Str, Ste, k, members):
    from tsfm.model.intervals import STATS, interval_features, sample_questions
    C, L = Ptr.shape[1:]
    out = []
    for i in range(members):
        q = sample_questions(C, L, k, np.random.default_rng(i), len(STATS))
        Ftr, Fte = interval_features(Ptr, q), interval_features(Pte, q)
        if Str is not None:
            Ftr = np.hstack([Ftr, Str]).astype(np.float32)
            Fte = np.hstack([Fte, Ste]).astype(np.float32)
        out.append((Ftr, Fte))
    return out


def run_members(feats, ytr):
    """Fit + predict every member; returns mean proba, S2 s, model s, wall s."""
    from eval_pyr import predict_proba, tabpfn
    T["s2"] = T["model"] = 0.0
    probs = []
    _sync()
    t0 = time.perf_counter()
    for i, (Ftr, Fte) in enumerate(feats):
        clf = tabpfn(i, True).fit(Ftr, ytr)
        probs.append(predict_proba(clf, Fte))
    _sync()
    return np.mean(probs, 0), T["s2"], T["model"], time.perf_counter() - t0


def micro(variants, reps, out_rows, meta):
    import torch
    mod, x, a, kw = CAP["mod"], CAP["x"], CAP["a"], CAP["kw"]
    shape = "x".join(map(str, x.shape))
    print(f"\n== micro  captured S2 input {tuple(x.shape)} (full call {CAP['full_shape']}) "
          f"autocast={CAP['ac']} {CAP['ac_dtype']}", flush=True)
    ref, t_ref = None, None
    for v in variants:
        row = dict(meta, part="micro", variant=v, shape=shape)
        try:
            set_variant(v)
            with torch.inference_mode(), torch.autocast("cuda", dtype=CAP["ac_dtype"],
                                                         enabled=CAP["ac"]):
                fn = CUR["agg"]
                t0 = time.perf_counter()
                for _ in range(3):
                    y = fn(mod, x, *a, **kw)
                _sync()
                row["warmup_s"] = round(time.perf_counter() - t0, 3)
                ts = []
                for _ in range(reps):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    y = fn(mod, x, *a, **kw)
                    e1.record()
                    _sync()
                    ts.append(e0.elapsed_time(e1) / 1000)
            y = y.float()
            ms = float(np.median(ts))
            if ref is None:
                ref, t_ref = y, ms
            row.update(s2_s=round(ms, 6), s2_speedup=round(t_ref / ms, 3),
                       max_abs_diff=float((y - ref).abs().max()))
            print(f"   {v:13s} {1000 * ms:8.2f} ms  x{t_ref / ms:5.2f}   "
                  f"max|diff| {row['max_abs_diff']:.2e}  (|ref| max {float(ref.abs().max()):.2f})",
                  flush=True)
        except Exception as e:  # noqa: BLE001  keep going: e.g. Triton unsupported on this GPU
            traceback.print_exc()
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        out_rows.append(row)
    set_variant("orig")


def e2e(ds, data, variants, members, k, out_rows, meta):
    from sklearn.metrics import average_precision_score, roc_auc_score
    Ptr, ytr, Pte, yte, Str, Ste = data
    feats = features(Ptr, Pte, Str, Ste, k, members)
    small = features(Ptr[:300], Pte[:100], None if Str is None else Str[:300],
                     None if Ste is None else Ste[:100], k, 1)
    print(f"\n== e2e {ds}  n_train={len(Ptr)} n_test={len(Pte)} cols={feats[0][0].shape[1]} "
          f"members={members}", flush=True)
    ref = None
    for v in variants:
        row = dict(meta, part="e2e", dataset=ds, variant=v, n_train=len(Ptr), n_test=len(Pte),
                   members=members)
        try:
            set_variant(v)
            t0 = time.perf_counter()
            run_members(small, ytr[:300])  # compile / kernel warmup, not counted
            row["warmup_s"] = round(time.perf_counter() - t0, 1)
            p, s2, mdl, wall = run_members(feats, ytr)
            if ref is None:
                ref = dict(p=p, s2=s2, model=mdl, wall=wall)
            binary = p.shape[1] == 2
            row.update(s2_s=round(s2, 2), model_s=round(mdl, 2), wall_s=round(wall, 2),
                       s2_speedup=round(ref["s2"] / s2, 3),
                       model_speedup=round(ref["model"] / mdl, 3),
                       wall_speedup=round(ref["wall"] / wall, 3),
                       max_abs_diff=float(np.abs(p - ref["p"]).max()),
                       argmax_agree=float((p.argmax(1) == ref["p"].argmax(1)).mean()),
                       auroc=roc_auc_score(yte, p[:, 1] if binary else p, multi_class="ovr"),
                       auprc=average_precision_score(yte, p[:, 1]) if binary else "")
            print(f"   {v:13s} S2 {s2:7.1f}s x{row['s2_speedup']:.2f}  model {mdl:7.1f}s "
                  f"x{row['model_speedup']:.2f}  wall {wall:7.1f}s x{row['wall_speedup']:.2f}  "
                  f"AUROC {row['auroc']:.4f} AUPRC {row['auprc'] if binary else '-'}  "
                  f"max|dp| {row['max_abs_diff']:.1e}  warmup {row['warmup_s']}s", flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        out_rows.append(row)
    set_variant("orig")


def write(rows):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerows(rows)


def selftest() -> int:
    """CPU: cache must be bit-identical to upstream; half close; same for interleaved."""
    import torch
    from tabpfn.architectures import tabpfn_v3 as v3
    torch.manual_seed(0)
    rope = v3.RotaryEmbedding(dim=16, theta=100_000)
    ok = True
    for dt in (torch.float32, torch.float16):
        for inter in (False, True):
            t = torch.randn(3, 8, 517, 16).to(dt).transpose(1, 2)  # strided like the real call
            ref = v3.apply_rope(t, rope.freqs, interleaved=inter)
            for name, fn in (("cache", rope_cache), ("half", rope_half)):
                for _ in range(2):  # second call = cached cos/sin
                    out = fn(t, rope.freqs, interleaved=inter)
                d = float((out.float() - ref.float()).abs().max())
                exact = torch.equal(out, ref)
                print(f"   {str(dt):14s} interleaved={inter!s:5s} {name:6s} max|diff| {d:.2e} "
                      f"bit-exact {exact}  dtype {out.dtype}")
                if name == "cache" and not exact:
                    ok = False
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--parts", default="micro,e2e")
    p.add_argument("--variants", default=",".join(ALL_VARIANTS))
    p.add_argument("--datasets", default="P19")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--micro-rows", type=int, default=4096)
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()
    if args.selftest:
        return selftest()

    import torch
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64  # new model instance per fit: avoid eager fallback
    install()
    variants = args.variants.split(",")
    parts = args.parts.split(",")
    meta = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                gpu=torch.cuda.get_device_name(0), host=socket.gethostname())
    print(f"GPU {meta['gpu']}  torch {torch.__version__}  variants {variants}", flush=True)
    rows: list[dict] = []
    datasets = args.datasets.split(",")
    data = {ds: load(ds, args.split) for ds in datasets}

    if "micro" in parts:
        Ptr, ytr, Pte, yte, Str, Ste = data[datasets[0]]
        CAP.update(on=True, rows=args.micro_rows)
        n = min(len(Ptr), 8000)  # a real-sized fit with row chunking active, 1 member
        feats = features(Ptr[:n], Pte[:1000], None if Str is None else Str[:n],
                         None if Ste is None else Ste[:1000], args.k, 1)
        run_members(feats, ytr[:n])
        CAP["on"] = False
        micro([v for v in variants if v != "orig2"], args.reps, rows, dict(meta, dataset=datasets[0]))
        for key in ("mod", "x", "a", "kw"):
            CAP.pop(key, None)  # keep "on" (read by the S2 dispatcher)
        torch.cuda.empty_cache()
        write(rows)
        rows = []

    if "e2e" in parts:
        for ds in datasets:
            e2e(ds, data[ds], variants, args.members, args.k, rows, meta)
            write(rows)
            rows = []
    from torch._dynamo.utils import counters
    print("\ndynamo counters:", {k: dict(v) for k, v in counters.items() if k in
                                 ("stats", "graph_break", "recompiles")}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
