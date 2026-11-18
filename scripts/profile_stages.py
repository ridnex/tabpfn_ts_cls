"""Where does TabPFN-3 spend its time? Per-stage GPU timing on the Raindrop protocol (split 1).

    python scripts/profile_stages.py                       # all three experiments
    python scripts/profile_stages.py --exps full --datasets P12

Method = our interval features (K=512, base stats, NaN kept, 8 members, all_features), as in
time_raindrop.py. TabPFN-3 code is not changed: its stage functions are wrapped at class level
with torch.cuda.synchronize() timers (outputs identical, timers add a little sync overhead).

Stages (TabPFN-3 report naming):
    s1  = per-column distribution embedder (induced attention over rows, 128 inducing points);
          includes the train-row inducing pass of the chunked inference path
    s2  = column aggregator (full attention over the columns of each row, 4 CLS tokens, 3 blocks)
    s3  = ICL transformer (24 blocks, rows attend to train rows)
    dec = many-class decoder (test rows attend to train rows)
Each stage is split into attn / mlp / rest. `model_other` = model forward minus the stages
(preprocessing inside the model, grouping, embedding); `outside` = fit + predict wall time minus
model forward (sklearn preprocessors, checkpoint load, ensembling).

Experiments:
    full  : P12 / P19 / PAM, all train rows as context, all test rows, 8 members (the real workload)
    rows  : P19, 1 member, 1000 test rows, context 2k / 5k / 10k / 20k / all train rows
    cols  : P19, 1 member, 1000 test rows, 10k context, K = 128 / 512 / 1024 / 2048
    pyr   : PYRREGULAR datasets from --pyr (e.g. Taxi), all train / test rows, --pyr-members members
Rows go to results/profile_stages.csv (long format: one row per part).
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_pyr import nan_pool, predict_proba, tabpfn  # noqa: E402

NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz",
       "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz",
       "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz",
       "PN12": ROOT / "data/physionet2012/pn12.npz"}
OUT = ROOT / "results" / "profile_stages.csv"
FIELDS = ["timestamp", "exp", "dataset", "n_train", "n_test", "n_cols", "k", "members", "part",
          "seconds", "calls", "gpu", "host", "notes"]

T = defaultdict(float)   # part -> seconds
N = defaultdict(int)     # part -> calls
STACK: list[str] = []    # current stage


def _sync():
    import torch
    torch.cuda.synchronize()


def _timed(fn, part, stage=False):
    """Wrap fn: time it (synced) under `part`; stage=True pushes it as the current stage,
    stage=False files it under '<current stage>_<part>' (attn / mlp inside a stage)."""
    def wrapper(*a, **kw):
        key = part if stage else (f"{STACK[-1]}_{part}" if STACK else None)
        if key is None or (stage and STACK and STACK[-1] == part):  # nested same stage
            return fn(*a, **kw)
        _sync()
        t0 = time.perf_counter()
        if stage:
            STACK.append(part)
        try:
            return fn(*a, **kw)
        finally:
            if stage:
                STACK.pop()
            _sync()
            T[key] += time.perf_counter() - t0
            N[key] += 1
    return wrapper


def install():
    from tabpfn.architectures import tabpfn_v3 as v3
    v3.TabPFNV3.forward = _timed(v3.TabPFNV3.forward, "model", stage=True)
    v3.TabPFNV3._compute_all_inducing_hidden = _timed(v3.TabPFNV3._compute_all_inducing_hidden,
                                                      "s1", stage=True)
    v3.FeatureDistributionEmbedder.forward = _timed(v3.FeatureDistributionEmbedder.forward, "s1", True)
    v3.ColumnAggregator.forward = _timed(v3.ColumnAggregator.forward, "s2", stage=True)
    v3.ICLTransformerBlock.forward = _timed(v3.ICLTransformerBlock.forward, "s3", stage=True)
    v3.ManyClassDecoder.forward = _timed(v3.ManyClassDecoder.forward, "dec", stage=True)
    for cls in (v3.Attention, v3.CrossAttention, v3.ICLAttention):
        cls.forward = _timed(cls.forward, "attn")
    v3.MLP.forward = _timed(v3.MLP.forward, "mlp")
    # TabPFN's own preprocessing ("prep"): input checks / cleaning, per-estimator sklearn
    # pipelines (fit on train, transform test), host->GPU copy and GPU preprocessing
    import tabpfn.classifier as tc
    import tabpfn.inference as ti
    import tabpfn.preprocessing.ensemble as te
    tc.TabPFNClassifier._initialize_dataset_preprocessing = _timed(
        tc.TabPFNClassifier._initialize_dataset_preprocessing, "prep", True)
    tc.ensure_compatible_predict_input_sklearn = _timed(tc.ensure_compatible_predict_input_sklearn, "prep", True)
    te.TabPFNEnsemblePreprocessor.fit_transform_ensemble_members = _timed(
        te.TabPFNEnsemblePreprocessor.fit_transform_ensemble_members, "prep", True)
    te.TabPFNEnsembleMember.transform_X_test = _timed(te.TabPFNEnsembleMember.transform_X_test, "prep", True)
    ti._prepare_model_inputs = _timed(ti._prepare_model_inputs, "prep", True)
    ti._maybe_run_gpu_preprocessing = _timed(ti._maybe_run_gpu_preprocessing, "prep", True)


EST = 0  # TabPFN estimators per member (0 = default 8), --estimators
METHOD = "interval"  # --method: interval (CPU features) | interval_gpu | rocketpfn_nonorm[_gpu] | flat


def features(Ptr, Pte, k, i):
    """One member's (train, test) features + its TabPFN classifier, for METHOD."""
    if METHOD == "flat":  # = eval_raindrop_p12.run_flat: raw flattened series, TabPFN defaults
        return Ptr.reshape(len(Ptr), -1), Pte.reshape(len(Pte), -1), tabpfn(0, False, n_estimators=EST)
    if METHOD == "rocketpfn_nonorm":  # = eval_pyr.run_rocketpfn --rocket-no-norm (1000 kernels / group)
        from aeon.transformations.collection.convolution_based import Rocket
        import os
        nj = min(8, len(os.sched_getaffinity(0)))  # = the job's CPUs (eval runs use --n-jobs 6)
        rocket = Rocket(n_kernels=1000, normalise=False, random_state=i, n_jobs=nj)
        return rocket.fit_transform(Ptr), rocket.transform(Pte), tabpfn(i, False, n_estimators=EST)
    if METHOD in ("rocketpfn_nonorm_gpu", "rocketpfn_masked_gpu"):  # same kernels as aeon (fit only draws them), GPU features
        from aeon.transformations.collection.convolution_based import Rocket
        kern = Rocket(n_kernels=1000, random_state=i).fit(np.zeros(Ptr[:1].shape)).kernels  # shape only
        return GPU[0].transform(kern), GPU[1].transform(kern), tabpfn(i, False, n_estimators=EST)
    from tsfm.model.intervals import STATS, interval_features, sample_questions
    C, L = Ptr.shape[1:]
    q = sample_questions(C, L, k, np.random.default_rng(i), len(STATS))
    if METHOD == "interval_gpu":
        Ftr, Fte = GPU[0].features(q), GPU[1].features(q)
    else:
        Ftr, Fte = interval_features(Ptr, q), interval_features(Pte, q)
    return Ftr, Fte, tabpfn(i, True, n_estimators=EST)


GPU: list = []  # IntervalGPU / RocketGPU (train, test) for interval_gpu / rocketpfn_nonorm_gpu


def run(Ptr, ytr, Pte, Str, Ste, k, members):
    T.clear()
    N.clear()
    wall = feat = 0.0
    n_cols = 0
    proba = 0.0
    _sync()
    t0 = time.perf_counter()
    if METHOD == "rocketpfn_nonorm":  # linear interpolation of the NaN gaps (once, shared by groups)
        from eval_pyr import interpolate
        Ptr, Pte = interpolate(Ptr).astype(np.float64), interpolate(Pte).astype(np.float64)
    if METHOD == "interval_gpu":
        from tsfm.model.intervals_gpu import IntervalGPU
        GPU[:] = [IntervalGPU(Ptr), IntervalGPU(Pte)]
    if METHOD == "rocketpfn_nonorm_gpu":  # interpolation on the GPU too (same numbers as CPU)
        from tsfm.model.rocket_gpu import RocketGPU, interpolate_gpu
        Ptr, Pte = interpolate_gpu(Ptr), interpolate_gpu(Pte)
        GPU[:] = [RocketGPU(Ptr), RocketGPU(Pte)]
    if METHOD == "rocketpfn_masked_gpu":  # no filling: real observations only (NaN kept)
        from tsfm.model.rocket_gpu import RocketGPU
        GPU[:] = [RocketGPU(Ptr, masked=True), RocketGPU(Pte, masked=True)]
    _sync()
    feat += time.perf_counter() - t0
    for i in range(members):
        t0 = time.perf_counter()
        Ftr, Fte, clf = features(Ptr, Pte, k, i)
        feat += time.perf_counter() - t0
        if Str is not None:
            Ftr = np.hstack([Ftr, Str]).astype(np.float32)
            Fte = np.hstack([Fte, Ste]).astype(np.float32)
        n_cols = Ftr.shape[1]
        _sync()
        t0 = time.perf_counter()
        clf.fit(Ftr, ytr)
        proba = proba + predict_proba(clf, Fte)
        _sync()
        wall += time.perf_counter() - t0
    if GPU:
        import torch
        GPU.clear()
        torch.cuda.empty_cache()
    parts = dict(T)
    calls = dict(N)
    parts["wall"] = wall
    parts["feat"] = feat
    parts["total"] = feat + wall
    parts["outside"] = wall - parts.get("model", 0.0)
    parts["model_other"] = parts.get("model", 0.0) - sum(parts.get(s, 0.0) for s in ("s1", "s2", "s3", "dec"))
    parts["others"] = wall - parts.get("prep", 0.0) - sum(parts.get(s, 0.0) for s in ("s1", "s2", "s3", "dec"))
    for s in ("s1", "s2", "s3", "dec"):
        parts[f"{s}_rest"] = parts.get(s, 0.0) - parts.get(f"{s}_attn", 0.0) - parts.get(f"{s}_mlp", 0.0)
    return parts, calls, n_cols, proba / members


def report(tag, parts, n_cols):
    w = parts["total"]
    order = ["feat", "prep", "s1", "s2", "s3", "dec", "others"]
    print(f"\n== {tag}  cols={n_cols}  total={w:.1f}s", flush=True)
    for p in order:
        s = parts.get(p, 0.0)
        sub = "  ".join(f"{x}={parts.get(f'{p}_{x}', 0.0):.1f}" for x in ("attn", "mlp", "rest")) \
            if p in ("s1", "s2", "s3", "dec") else ""
        print(f"   {p:12s} {s:8.1f}s  {100 * s / w:5.1f}%   {sub}", flush=True)


def write(rows):
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exps", default="full,rows,cols")
    p.add_argument("--datasets", default="P12,P19", help="datasets for the full experiment")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--rows", default="2000,5000,10000,20000,all")
    p.add_argument("--cols", default="128,512,1024,2048")
    p.add_argument("--scale-test", type=int, default=1000)
    p.add_argument("--scale-ctx", type=int, default=10000)
    p.add_argument("--pyr", default="Taxi", help="PYRREGULAR datasets for the pyr experiment")
    p.add_argument("--pyr-members", type=int, default=1)
    p.add_argument("--student", default=None, help="distilled hybrid Stage 2 checkpoint")
    p.add_argument("--estimators", type=int, default=0, help="TabPFN estimators per member (0 = 8)")
    p.add_argument("--method", choices=["interval", "interval_gpu", "rocketpfn_nonorm", "rocketpfn_nonorm_gpu", "rocketpfn_masked_gpu", "flat"], default="interval",
                   help="features; rocketpfn_nonorm: --members = Rocket groups (10 as in our runs)")
    args = p.parse_args()
    global EST, METHOD
    EST = args.estimators
    METHOD = args.method
    import torch
    import eval_pyr
    eval_pyr.STUDENT = args.student
    if args.student:
        import tsfm.model.hybrid  # noqa: F401  patch Attention.forward before the timers wrap it
    install()
    gpu = torch.cuda.get_device_name(0)
    exps = args.exps.split(",")

    YTE = {}

    def load(ds):
        d = np.load(NPZ[ds])
        tr, te = d[f"s{args.split}_train"], d[f"s{args.split}_test"]
        X, y, S = d["X"], d["y"], d["static"]
        P = nan_pool(X, 2048)
        has_s = S.shape[1] > 0
        YTE[ds] = y[te]
        return P[tr], y[tr], P[te], (S[tr] if has_s else None), (S[te] if has_s else None)

    def go(exp, ds, Ptr, ytr, Pte, Str, Ste, k, members, yte=None):
        parts, calls, nc, proba = run(Ptr, ytr, Pte, Str, Ste, k, members)
        report(f"{exp} {ds} {METHOD} n_train={len(Ptr)} n_test={len(Pte)} k={k} members={members}", parts, nc)
        acc = []
        if yte is not None and proba.shape[1] == 2:
            from sklearn.metrics import average_precision_score, roc_auc_score
            au, ap = roc_auc_score(yte, proba[:, 1]), average_precision_score(yte, proba[:, 1])
            acc = [f"auroc={au:.4f}", f"auprc={ap:.4f}"]
            print(f"   AUROC {100 * au:.1f}  AUPRC {100 * ap:.1f}", flush=True)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write([dict(timestamp=ts, exp=exp, dataset=ds, n_train=len(Ptr), n_test=len(Pte), n_cols=nc,
                    k=k, members=members, part=pt, seconds=round(s, 3), calls=calls.get(pt, ""),
                    gpu=gpu, host=socket.gethostname(), notes=" ".join(([f"student={args.student}"] if args.student else [])
                                   + ([f"split={args.split}"] if exp == "full" else [])
                                   + ([f"estimators={EST}"] if EST else [])
                                   + ([f"method={METHOD}"] if METHOD != "interval" else []) + acc))
               for pt, s in sorted(parts.items())])

    data = {ds: load(ds) for ds in {*args.datasets.split(","), "P19"}}
    # warmup (CUDA init, kernels, checkpoint file cache); not recorded
    Ptr, ytr, Pte, Str, Ste = data["P19"]
    run(Ptr[:300], ytr[:300], Pte[:100], None if Str is None else Str[:300],
        None if Ste is None else Ste[:100], args.k, 1)

    if "full" in exps:
        for ds in args.datasets.split(","):
            go("full", ds, *data[ds], args.k, args.members, yte=YTE[ds])

    rng = np.random.default_rng(0)
    Ptr, ytr, Pte, Str, Ste = data["P19"]
    te = rng.permutation(len(Pte))[:args.scale_test]
    perm = rng.permutation(len(Ptr))  # nested subsets: first n of one permutation

    def sub(n):
        i = perm[:n]
        return (Ptr[i], ytr[i], Pte[te], None if Str is None else Str[i],
                None if Ste is None else Ste[te])

    if "rows" in exps:
        for r in args.rows.split(","):
            n = len(Ptr) if r == "all" else min(int(r), len(Ptr))
            go("rows", "P19", *sub(n), args.k, 1)
    if "cols" in exps:
        for k in map(int, args.cols.split(",")):
            go("cols", "P19", *sub(args.scale_ctx), k, 1)
    if "pyr" in exps:
        from eval_pyr import load as load_pyr
        for ds in args.pyr.split(","):
            Xtr, ytr, Xte, _ = load_pyr(ds)
            classes, ytr = np.unique(ytr, return_inverse=True)
            go("pyr", ds, nan_pool(Xtr, 2048), ytr, nan_pool(Xte, 2048), None, None,
               args.k, args.pyr_members)
    print("===== done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
