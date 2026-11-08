"""Per-operation timing of TabPFN-3 (teacher): which operation inside each stage is slow.

    python scripts/profile_ops.py --datasets P19,Taxi [--student ckpt] [--passes ops,kernels,prep]

Same workload as profile_stages.py (interval features K=512, base stats, NaN kept, all features,
1 member; P19 Raindrop split 1 with all train / test rows, PYRREGULAR Taxi all rows). Three passes:

  ops      every TabPFN module call and the functional ops inside them (attention kernel, RoPE,
           residual / chunk wrapper) get a cuda-synced timer. Time is *exclusive* (a module's
           own time without its timed children), so a container's leftover = its reshapes,
           transposes, copies, cat. One row per op path, plus an op-type summary per stage.
  kernels  torch.profiler on the first predict chunk (10k test rows, all train rows), no sync
           timers: GPU time per kernel, grouped by kernel type (matmul / attention / copy ...)
           and by stage (record_function ranges).
  prep     cProfile of fit + predict (no timers): where the time outside the model forward goes
           (TabPFN sklearn-side preprocessing, ensembling, data movement).

Out: results/profile_ops.csv, results/profile_kernels.csv, results/profile_prep_<ds>_<gpu>_<model>.txt.
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import io
import pstats
import re
import socket
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pyr  # noqa: E402
from eval_pyr import nan_pool, predict_proba, tabpfn  # noqa: E402

NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz",
       "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz",
       "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz"}
OUT_OPS = ROOT / "results" / "profile_ops.csv"
OUT_KER = ROOT / "results" / "profile_kernels.csv"

MODE = {"m": None}            # None (off) | "time" (synced timers) | "range" (record_function)
T = defaultdict(float)        # op path -> exclusive seconds
N = defaultdict(int)          # op path -> calls
FRAMES: list[list] = []       # [key, t0, child seconds]


# ---------------------------------------------------------------- instrumentation

def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _norm(name: str) -> str:
    return re.sub(r"(layers|blocks|icl_blocks)\.\d+", r"\1.*", name)


class _Frame:
    """Context manager: exclusive synced timer ("time") or a profiler range ("range")."""
    __slots__ = ("key", "rf")

    def __init__(self, key):
        self.key = key

    def __enter__(self):
        if MODE["m"] == "time":
            _sync()
            FRAMES.append([self.key, time.perf_counter(), 0.0])
        elif MODE["m"] == "range":
            import torch
            self.rf = torch.profiler.record_function(self.key)
            self.rf.__enter__()

    def __exit__(self, *exc):
        if MODE["m"] == "time":
            _sync()
            key, t0, child = FRAMES.pop()
            el = time.perf_counter() - t0
            T[key] += el - child
            N[key] += 1
            if FRAMES:
                FRAMES[-1][2] += el
        elif MODE["m"] == "range":
            self.rf.__exit__(*exc)
        return False


def _parent() -> str:
    return FRAMES[-1][0] if FRAMES else "outside"


def _wrap_fn(owner, attr, label, method=False):
    """Time a function / method as `<current op path>.<label>` (or `model.<label>` for methods
    of the model class)."""
    fn = getattr(owner, attr)

    def wrapper(*a, **kw):
        if MODE["m"] is None:
            return fn(*a, **kw)
        if MODE["m"] == "time":
            key = f"{_parent()}.{label}"
        else:
            key = label
        if method and hasattr(a[0], "_prof_name"):
            key = f"{a[0]._prof_name}.{label}"
        with _Frame(key):
            return fn(*a, **kw)
    setattr(owner, attr, wrapper)


def install(student: bool):
    import torch
    from tabpfn.architectures import tabpfn_v3 as v3
    if student:
        from tsfm.model import hybrid  # patch attention before the timers wrap it
        _wrap_fn(hybrid, "scaled_dot_product_attention", "sdpa")  # Stage 2 inducing attention
        _wrap_fn(hybrid, "phi", "phi")  # Stage 3 linear attention: feature map
        _wrap_fn(hybrid, "linear_attend", "linear_attn")  # Stage 3 linear attention: sums + readout

    orig_call = torch.nn.Module.__call__

    def call(self, *a, **kw):
        name = getattr(self, "_prof_name", None)
        if MODE["m"] is None or name is None:
            return orig_call(self, *a, **kw)
        with _Frame(name):
            return orig_call(self, *a, **kw)
    torch.nn.Module.__call__ = call

    orig_fwd = v3.TabPFNV3.forward

    def model_forward(self, *a, **kw):
        if not getattr(self, "_prof_tagged", False):
            for n, m in self.named_modules():
                if n:
                    m._prof_name = _norm(n)
            self._prof_tagged = True
        return orig_fwd(self, *a, **kw)
    v3.TabPFNV3.forward = model_forward
    # the model itself is the root frame (its own _prof_name)
    orig_tag = v3.TabPFNV3.__call__

    def model_call(self, *a, **kw):
        self._prof_name = "model"
        return orig_tag(self, *a, **kw)
    v3.TabPFNV3.__call__ = model_call

    # functional ops inside modules
    _wrap_fn(v3, "scaled_dot_product_attention", "sdpa")
    _wrap_fn(v3, "apply_rope", "rope")
    _wrap_fn(v3, "chunked_evaluate_maybe_inplace", "chunk_wrap")
    # methods that are not module calls
    for m in ("_stages_0_to_2", "_preprocess_and_group", "_preprocess_raw", "_group_features",
              "_compute_all_inducing_hidden", "_process_col_chunk", "_process_row_chunk",
              "_prepare_y", "_embed_icl_y", "_embed_col_y"):
        if hasattr(v3.TabPFNV3, m):
            _wrap_fn(v3.TabPFNV3, m, m, method=True)
    _wrap_fn(v3.TransformerBlock, "forward_cross", "forward_cross", method=True)
    _wrap_fn(v3.InducedSelfAttentionBlock, "_induced_attention", "induced", method=True)


# ---------------------------------------------------------------- labels

def stage_of(key: str) -> str:
    if "feature_distribution_embedder" in key or "_compute_all_inducing_hidden" in key \
            or "_process_col_chunk" in key:
        return "s1"
    if "column_aggregator" in key:
        return "s2"
    if "icl_blocks" in key:
        return "s3"
    if "decoder" in key:
        return "dec"
    if key == "outside":
        return "outside"
    return "s0/other"


def op_type(key: str) -> str:
    last = key.split(".")[-1]
    if "softmax_scaling_layer" in key:
        return "softmax-scaling MLP"
    if last in ("q_projection", "k_projection", "v_projection"):
        return "q/k/v projection"
    if last == "out_projection":
        return "out projection"
    if last == "sdpa":
        return "attention kernel"
    if last == "rope":
        return "RoPE"
    if last == "phi":
        return "linear attn: feature map phi"
    if last == "linear_attn":
        return "linear attn: sums + readout"
    if "norm" in last or last in ("out_ln",):
        return "norm"
    if re.search(r"mlp\.0$", key) or last == "fc1":
        return "MLP fc1"
    if re.search(r"mlp\.1$", key):
        return "MLP GELU"
    if re.search(r"mlp\.2$", key) or last == "fc2":
        return "MLP fc2"
    if last == "ctx":
        return "column context (mlp Stage 1)"
    if last == "chunk_wrap":
        return "residual add / chunking"
    if "embed" in last or "encoder" in last:  # not "feature_distribution_embedder.*" (Stage 1 glue)
        return "embedding"
    if last in ("_preprocess_and_group", "_preprocess_raw", "_group_features"):
        return "in-model preprocessing"
    return "glue: reshape / transpose / copy / cat"


def kernel_type(name: str) -> str:
    n = name.lower()
    if any(s in n for s in ("fmha", "flash", "attention", "mem_eff")):
        return "attention kernel"
    if any(s in n for s in ("gemm", "cutlass", "xmma", "volta_", "cublas", "gemv", "splitk")):
        return "matmul (GEMM)"
    if "softmax" in n:
        return "softmax"
    if "norm" in n:
        return "norm"
    if any(s in n for s in ("copy", "transpose", "cat", "concat", "index", "gather", "scatter")):
        return "copy / transpose / cat / index"
    if "memcpy" in n or "memset" in n:
        return "memcpy / memset"
    if "reduce" in n:
        return "reduction"
    if any(s in n for s in ("elementwise", "vectorized", "unrolled", "gelu", "tanh", "mul", "add")):
        return "elementwise"
    return "other"


# ---------------------------------------------------------------- data / run

def load(ds, split):
    if ds in NPZ:
        d = np.load(NPZ[ds])
        tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
        X, y, S = d["X"], d["y"], d["static"]
        P = nan_pool(X, 2048)
        has_s = S.shape[1] > 0
        return P[tr], y[tr], P[te], (S[tr] if has_s else None), (S[te] if has_s else None)
    Xtr, ytr, Xte, _ = eval_pyr.load(ds)
    _, ytr = np.unique(ytr, return_inverse=True)
    return nan_pool(Xtr, 2048), ytr, nan_pool(Xte, 2048), None, None


def features(Ptr, Pte, Str, Ste, k, seed=0):
    from tsfm.model.intervals import STATS, interval_features, sample_questions
    C, L = Ptr.shape[1:]
    q = sample_questions(C, L, k, np.random.default_rng(seed), len(STATS))
    t0 = time.perf_counter()
    Ftr, Fte = interval_features(Ptr, q), interval_features(Pte, q)
    if Str is not None:
        Ftr = np.hstack([Ftr, Str]).astype(np.float32)
        Fte = np.hstack([Fte, Ste]).astype(np.float32)
    return Ftr, Fte, time.perf_counter() - t0


def fit_predict(Ftr, ytr, Fte):
    _sync()
    t0 = time.perf_counter()
    clf = tabpfn(0, True).fit(Ftr, ytr)
    predict_proba(clf, Fte)
    _sync()
    return time.perf_counter() - t0


def pass_ops(ds, Ftr, ytr, Fte, info, rows_out):
    T.clear()
    N.clear()
    MODE["m"] = "time"
    try:
        wall = fit_predict(Ftr, ytr, Fte)
    finally:
        MODE["m"] = None
    model = sum(T.values())  # only model code is timed
    rows = [(k, v, N[k]) for k, v in T.items()]
    by_stage = defaultdict(float)
    by_type = defaultdict(float)
    for k, v, _ in rows:
        by_stage[stage_of(k)] += v
        by_type[(stage_of(k), op_type(k))] += v
    print(f"\n==== ops {ds}  wall={wall:.1f}s  model forward={model:.1f}s  "
          f"outside model (prep)={wall - model:.1f}s  {info}", flush=True)
    for st in ("s0/other", "s1", "s2", "s3", "dec"):
        if by_stage[st] == 0:
            continue
        print(f"\n  {st}: {by_stage[st]:.1f}s  ({100 * by_stage[st] / wall:.1f}% of wall)", flush=True)
        for (s, t), v in sorted(by_type.items(), key=lambda kv: -kv[1]):
            if s == st and v > 0.0005 * wall:
                print(f"     {t:40s} {v:8.2f}s  {100 * v / by_stage[st]:5.1f}% of stage", flush=True)
    print("\n  top 25 op paths (exclusive time):", flush=True)
    for k, v, n in sorted(rows, key=lambda r: -r[1])[:25]:
        print(f"     {v:8.2f}s  {100 * v / wall:5.1f}%  calls={n:6d}  {k}", flush=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for k, v, n in rows:
        rows_out.append(dict(timestamp=ts, dataset=ds, stage=stage_of(k), op_type=op_type(k), op=k,
                             seconds=round(v, 4), calls=n, info=info))
    rows_out.append(dict(timestamp=ts, dataset=ds, stage="outside", op_type="prep (wall - model)",
                         op="outside", seconds=round(wall - model, 4), calls=1, info=info))
    rows_out.append(dict(timestamp=ts, dataset=ds, stage="total", op_type="wall", op="wall",
                         seconds=round(wall, 4), calls=1, info=info))


def pass_kernels(ds, Ftr, ytr, Fte, info, rows_out):
    import torch
    from torch.profiler import ProfilerActivity, profile
    clf = tabpfn(0, True).fit(Ftr, ytr)  # kernels are warm from the start-up run / ops pass
    chunk = Fte[:10000]
    MODE["m"] = "range"
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            clf.predict_proba(chunk)
            torch.cuda.synchronize()
    finally:
        MODE["m"] = None
    by_type = defaultdict(float)
    by_stage_type = defaultdict(float)
    by_kernel = defaultdict(lambda: [0.0, 0])
    attributed = 0.0
    for e in prof.events():
        ks = getattr(e, "kernels", None) or []
        if not ks:
            continue
        p, path = e, []
        while p is not None:
            path.append(p.name)
            p = p.cpu_parent
        key = next((n for n in path if n.startswith(("feature_", "column_", "icl_", "model", "_")) or
                    "decoder" in n), "")
        st = stage_of(key) if key else "s0/other"
        for k in ks:
            dur = k.duration / 1e6  # us -> s
            kt = kernel_type(k.name)
            by_type[kt] += dur
            by_stage_type[(st, kt)] += dur
            by_kernel[k.name][0] += dur
            by_kernel[k.name][1] += 1
            attributed += dur
    total = attributed
    print(f"\n==== kernels {ds}  first predict chunk ({len(chunk)} test rows, {len(Ftr)} train rows): "
          f"GPU kernel time {total:.1f}s  {info}", flush=True)
    if total == 0:
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30), flush=True)
        return
    for kt, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"     {kt:34s} {v:8.2f}s  {100 * v / total:5.1f}%", flush=True)
    for st in ("s0/other", "s1", "s2", "s3", "dec"):
        tot = sum(v for (s, _), v in by_stage_type.items() if s == st)
        if tot == 0:
            continue
        parts = "  ".join(f"{kt}={100 * v / tot:.0f}%" for (s, kt), v in
                          sorted(by_stage_type.items(), key=lambda kv: -kv[1]) if s == st and v > 0.01 * tot)
        print(f"  {st}: {tot:.1f}s   {parts}", flush=True)
    print("\n  top 15 kernels:", flush=True)
    for name, (v, n) in sorted(by_kernel.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"     {v:8.2f}s  {100 * v / total:5.1f}%  n={n:7d}  [{kernel_type(name)}] {name[:110]}",
              flush=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for (st, kt), v in by_stage_type.items():
        rows_out.append(dict(timestamp=ts, dataset=ds, stage=st, kernel_type=kt, kernel="(all)",
                             seconds=round(v, 4), count="", info=info))
    for name, (v, n) in sorted(by_kernel.items(), key=lambda kv: -kv[1][0])[:40]:
        rows_out.append(dict(timestamp=ts, dataset=ds, stage="(all)", kernel_type=kernel_type(name),
                             kernel=name[:300], seconds=round(v, 4), count=n, info=info))


def pass_prep(ds, Ftr, ytr, Fte, info):
    pr = cProfile.Profile()
    pr.enable()
    wall = fit_predict(Ftr, ytr, Fte)
    pr.disable()
    s = io.StringIO()
    st = pstats.Stats(pr, stream=s)
    st.sort_stats("cumulative").print_stats(r"(tabpfn/(?!architectures)|sklearn|scipy|numpy|eval_pyr)", 45)
    tag = ("A100" if "A100" in info else "V100") + ("_student" if "student=" in info else "_teacher")
    out = ROOT / "results" / f"profile_prep_{ds}_{tag}.txt"
    out.write_text(f"{info}\nwall={wall:.1f}s (cProfile on)\n\n" + s.getvalue())
    print(f"\n==== prep {ds}  wall={wall:.1f}s (cProfile)  -> {out}", flush=True)
    print("\n".join(s.getvalue().splitlines()[:70]), flush=True)


def write(path, rows):
    if not rows:
        return
    new = not path.exists()
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="P19,Taxi")
    p.add_argument("--passes", default="ops,kernels,prep")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--student", default=None)
    args = p.parse_args()
    import torch
    eval_pyr.STUDENT = args.student
    install(bool(args.student))
    gpu = torch.cuda.get_device_name(0)
    passes = args.passes.split(",")

    # warm-up on a small P19 slice (CUDA init, kernels, checkpoint file cache); not recorded
    Ptr, ytr, Pte, Str, Ste = load("P19", args.split)
    Ftr, Fte, _ = features(Ptr[:300], Pte[:100], None if Str is None else Str[:300],
                           None if Ste is None else Ste[:100], args.k)
    fit_predict(Ftr, ytr[:300], Fte)

    for ds in args.datasets.split(","):
        Ptr, ytr, Pte, Str, Ste = load(ds, args.split)
        Ftr, Fte, ft = features(Ptr, Pte, Str, Ste, args.k)
        info = (f"n_train={len(Ftr)} n_test={len(Fte)} cols={Ftr.shape[1]} members=1 gpu={gpu} "
                f"host={socket.gethostname()} features={ft:.1f}s"
                + (f" student={args.student}" if args.student else " teacher"))
        print(f"\n######## {ds}: {info}", flush=True)
        ops_rows, ker_rows = [], []
        if "ops" in passes:
            pass_ops(ds, Ftr, ytr, Fte, info, ops_rows)
            write(OUT_OPS, ops_rows)
        if "kernels" in passes:
            pass_kernels(ds, Ftr, ytr, Fte, info, ker_rows)
            write(OUT_KER, ker_rows)
        if "prep" in passes:
            pass_prep(ds, Ftr, ytr, Fte, info)
    print("===== done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
