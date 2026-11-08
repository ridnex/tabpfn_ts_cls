"""Zero-training baselines on the PYRREGULAR benchmark (34 irregular TS datasets).

    python scripts/eval_pyr.py --method rocketpfn --dataset DodgerLoopDay
    python scripts/eval_pyr.py --method flat --dataset JapaneseVowels
    python scripts/eval_pyr.py --method stage0 --dataset Physionet2012

Data: `ds["data"].irr.to_dense()` -> X (n, C, L), NaN = missing or padding
(time axis = each series' own observation order; real timestamps are not used).
Task, target and split come from the dataset's own "default" config.

- flat:      official TabPFN-3 on the flattened (C*L) series, NaN kept as is
             (TabPFN-3's own NaN indicator + mean imputation). If C*L > --flat-max-cols,
             time is NaN-mean pooled to floor(max/C) steps.
- rocketpfn: RocketPFN (arXiv 2606.21786): G=10 groups x 1000 multivariate ROCKET
             kernels -> TabPFN-3 per group, probabilities averaged. ROCKET needs dense
             input: per channel, linear interpolation between observed points, 0
             outside them (padding, as pyrregular's ROCKET pads with 0). If
             L > --rocket-max-len, time is NaN-mean pooled first.
- interval:  random (channel, window, stat) features on real points, NaN kept (run_interval).
- stage0:    our train-free Stage 0 (UCR 0.9016 recipe) per channel -> TabPFN-3, 8 members
             (see run_stage0). Same dense input as rocketpfn.

Both use TabPFNClassifier defaults + ignore_pretraining_limits (some datasets exceed
its row/feature limits). Full train set as context, no subsampling. One row per
dataset is appended to results/pyr/<method>.csv; failures are recorded too.
"""
from __future__ import annotations

import argparse
import csv
import socket
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["timestamp", "dataset", "method", "status", "n_train", "n_test", "n_channels",
          "length", "length_used", "n_features", "n_classes", "missing_frac",
          "f1_macro", "accuracy", "balanced_accuracy", "auroc", "auprc", "feature_time", "tabpfn_time",
          "total_time", "n_estimators", "gpu_name", "host", "notes"]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load(name: str):
    import pyrregular  # noqa: F401  registers the "irr" accessor and engine

    ds = pyrregular.load_dataset(name + ".h5")
    da = ds["data"]
    y, split = da.irr.get_task_target_and_split()
    X, _ = da.irr.to_dense()
    X = np.asarray(X, dtype=np.float32)
    y, split = np.asarray(y), np.asarray(split).astype(str)
    keep = ~(np.asarray([v is None or (isinstance(v, float) and np.isnan(v)) for v in y]))
    X, y, split = X[keep], y[keep], split[keep]
    tr, te = split == "train", split == "test"
    if not tr.any() or not te.any() or (tr | te).sum() != len(split):
        raise ValueError(f"unexpected split values {np.unique(split)}")
    return X[tr], y[tr], X[te], y[te]


def nan_pool(X: np.ndarray, n_out: int) -> np.ndarray:
    """(n, C, L) -> (n, C, n_out) NaN-mean over contiguous time bins."""
    L = X.shape[-1]
    if L <= n_out:
        return X
    edges = np.linspace(0, L, n_out + 1).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.stack([np.nanmean(X[..., a:b], -1) for a, b in zip(edges[:-1], edges[1:])], -1)


def interpolate(X: np.ndarray) -> np.ndarray:
    """Linear interpolation between observed points per (series, channel); 0 outside."""
    out = np.zeros_like(X)
    t = np.arange(X.shape[-1])
    for i in range(X.shape[0]):
        for c in range(X.shape[1]):
            v = X[i, c]
            ok = np.isfinite(v)
            if ok.sum() == 0:
                continue
            lo, hi = t[ok][0], t[ok][-1]
            out[i, c, lo:hi + 1] = np.interp(t[lo:hi + 1], t[ok], v[ok])
    return out


def obs_gap(M: np.ndarray) -> np.ndarray:
    """log1p(steps since the last observation) per (series, channel); 0 where observed,
    t+1 before the first observation. M: (n, C, L) bool mask."""
    g = np.zeros(M.shape, np.float32)
    last = np.full(M.shape[:2], -1)
    for t in range(M.shape[-1]):
        last = np.where(M[..., t], t, last)
        g[..., t] = t - last
    return np.log1p(g)


def miss_stats(M: np.ndarray) -> np.ndarray:
    """(n, C, L) mask -> (n, 3C): observed fraction, first and last observed step / L
    (never observed: first 1, last 0)."""
    L, any_ = M.shape[-1], M.any(-1)
    first = np.where(any_, M.argmax(-1), L) / L
    last = np.where(any_, L - 1 - M[..., ::-1].argmax(-1), -1) / L
    return np.concatenate([M.mean(-1), first, last], 1).astype(np.float32)


STUDENT: str | None = None  # --student: distilled hybrid checkpoint used instead of TabPFN-3
NO_SHUFFLE = False  # --no-feature-shuffle: keep the column order (TabPFN shuffles it per member)
# META_SHUFFLE=1 (env, v5 test "does the student use the metadata?"): metadata rows of the interval
# columns are permuted across columns (fixed seed) before set_meta, so each column gets wrong metadata
META_SHUFFLE = __import__("os").environ.get("META_SHUFFLE", "0") == "1"


_PRESETS: dict = {}  # STUDENT (None = TabPFN-3) -> preprocessing presets with no feature cap


def hybrid_cache() -> bool:
    from tsfm.model import hybrid
    return hybrid.STUDENT_CACHE


def tabpfn(seed: int, all_features: bool = False, n_estimators: int = 0):
    """TabPFN-3 defaults. `all_features`: lift the 200-features-per-estimator cap so
    every member sees every column (no feature subsampling). With STUDENT set, the
    distilled hybrid Stage 2 checkpoint is loaded instead (same preprocessing).
    `n_estimators` > 0 overrides TabPFN's default (8) estimators per classifier."""
    from tabpfn import TabPFNClassifier
    kw = {}
    if n_estimators > 0:
        kw["n_estimators"] = n_estimators
    if STUDENT:
        from tsfm.model.hybrid import student_classifier
        TabPFNClassifier = student_classifier()  # noqa: N806
        kw["model_path"] = STUDENT  # keep n_estimators override
    icfg = {"FEATURE_SHIFT_METHOD": None} if NO_SHUFFLE else {}
    clf = TabPFNClassifier(device="cuda", random_state=seed, ignore_pretraining_limits=True,
                           inference_config=icfg or None, **kw)
    if not all_features:
        return clf
    import dataclasses
    # v3's preprocessing presets live in the checkpoint: read them from a tiny fit (once per model).
    if STUDENT not in _PRESETS or not hybrid_cache():
        probe = TabPFNClassifier(device="cuda", ignore_pretraining_limits=True,
                                 **{k: v for k, v in kw.items() if k != "n_estimators"})
        probe.fit(np.random.default_rng(0).normal(size=(20, 3)), np.arange(20) % 2)
        _PRESETS[STUDENT] = [dataclasses.replace(c, max_features_per_estimator=100_000)
                             for c in probe.inference_config_.PREPROCESS_TRANSFORMS]
    cfgs = list(_PRESETS[STUDENT])
    return TabPFNClassifier(device="cuda", random_state=seed, ignore_pretraining_limits=True,
                            inference_config={**icfg, "PREPROCESS_TRANSFORMS": cfgs}, **kw)


def add_static(Ftr, Fte, args):
    """Append per-series static columns (args.static = (train, test)) if a caller set them."""
    st = getattr(args, "static", None)
    if st is None:
        return Ftr, Fte
    return np.hstack([Ftr, st[0]]).astype(np.float32), np.hstack([Fte, st[1]]).astype(np.float32)


def predict_proba(clf, X, chunk=10000):
    # Test rows never attend to each other, so chunking the test set is exact.
    return np.concatenate([clf.predict_proba(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def run_flat(Xtr, ytr, Xte, args, info):
    C, L = Xtr.shape[1:]
    if C * L > args.flat_max_cols:
        Lu = max(1, args.flat_max_cols // C)
        Xtr, Xte = nan_pool(Xtr, Lu), nan_pool(Xte, Lu)
    info["length_used"] = Xtr.shape[-1]
    Ftr, Fte = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    info["n_features"] = Ftr.shape[1]
    t0 = time.perf_counter()
    clf = tabpfn(0).fit(Ftr, ytr)
    p = predict_proba(clf, Fte)
    info["tabpfn_time"] = time.perf_counter() - t0
    info["n_estimators"] = int(clf.n_estimators_)
    return p


def run_rocketpfn(Xtr, ytr, Xte, args, info):
    from aeon.transformations.collection.convolution_based import Rocket

    Xtr, Xte = nan_pool(Xtr, args.rocket_max_len), nan_pool(Xte, args.rocket_max_len)
    info["length_used"] = Xtr.shape[-1]
    Xtr, Xte = interpolate(Xtr).astype(np.float64), interpolate(Xte).astype(np.float64)
    tf = tp = 0.0
    proba, n_est = 0.0, []
    for g in range(args.groups):
        seed = g  # matches RocketPFNClassifier(random_state=0): seed = 0 * 1000 + g
        t0 = time.perf_counter()
        rocket = Rocket(n_kernels=args.kernels, normalise=not args.rocket_no_norm,
                        random_state=seed, n_jobs=args.n_jobs)
        Ztr = rocket.fit_transform(Xtr)
        Zte = rocket.transform(Xte)
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        Ztr, Zte = add_static(Ztr, Zte, args)
        clf = tabpfn(seed, args.all_features).fit(Ztr, ytr)
        proba = proba + predict_proba(clf, Zte)
        tp += time.perf_counter() - t0
        n_est.append(int(clf.n_estimators_))
        print(f"  group {g}: feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
    info.update(feature_time=tf, tabpfn_time=tp, n_features=Ztr.shape[1],
                n_estimators="|".join(map(str, n_est)))
    return proba / args.groups


def run_stage0(Xtr, ytr, Xte, args, info):
    """Our best UCR model, train-free (A512x4 recipe: random filters, half on the first
    difference, 4 MultiRocket stats, original TabPFN-3, 8 members with own filter banks).

    Multivariate: each channel gets its own small random bank (--s0-filters per channel),
    standardised with its own train-row statistics inside Stage 0; features are
    concatenated. Same dense input as RocketPFN (interpolated, 0 outside observations).
    """
    import torch
    from tabpfn.architectures.interface import PerformanceOptions
    from tabpfn.architectures.tabpfn_v3 import TabPFNV3

    from tsfm.model.stage0 import Stage0
    from tsfm.model.stage0_gap import Stage0Gap
    from tsfm.model.tspfn import load_tspfn

    Xtr, Xte = nan_pool(Xtr, args.rocket_max_len), nan_pool(Xte, args.rocket_max_len)
    info["length_used"] = Xtr.shape[-1]
    n_tr = len(Xtr)
    Xr = np.concatenate([Xtr, Xte])  # NaN = not observed
    X = Xr if args.s0_gap else interpolate(Xr)  # gap-aware: keep NaN, filters see real points only
    if args.s0_series_norm:  # RocketPFN-style: z-normalise each series per channel (levels lost)
        X = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-8)
    static = None
    if args.s0_miss != "none":  # missingness: per-channel summary columns ...
        M = np.isfinite(Xr)
        static = miss_stats(M)
        mu, sd = static[:n_tr].mean(0), static[:n_tr].std(0) + 1e-6
        static = (static - mu) / sd
        if args.s0_miss == "full":  # ... plus mask and time-gap series through the filters
            X = np.concatenate([X, M.astype(np.float32), obs_gap(M)], 1)
    C = X.shape[1]
    # Keep the table near --s0-max-cols: fewer filters per channel when there are many channels.
    n_f = args.s0_filters
    if args.s0_budget:  # total filter budget split over channels (univariate gets all of it)
        n_f = max(n_f, args.s0_budget // C)
        n_f = min(n_f, max(args.s0_filters, args.s0_max_cols // (len(args.s0_stats or range(4)) * C)))
    else:
        n_f = min(n_f, args.s0_max_cols // (4 * C))
    n_f = max(2, n_f)
    dev = "cuda"
    model = load_tspfn(None).to(dev).eval()  # original TabPFN-3 weights
    use_bf16 = torch.cuda.is_bf16_supported()  # V100: fp32
    perf = PerformanceOptions(use_chunkwise_inference=True)
    y = torch.from_numpy(ytr).float().to(dev)
    n_cls = int(ytr.max()) + 1
    rng = np.random.default_rng(0)
    tf = tp = 0.0
    probas = []
    for i in range(args.s0_estimators):
        t0 = time.perf_counter()
        feats = []
        with torch.no_grad():
            for c in range(C):
                bank = (Stage0Gap if args.s0_gap else Stage0)(
                    n_random=n_f, n_trainable=0, kernel_size=9, max_log2_dilation=7, tau=0.1,
                    diff_frac=args.s0_diff, stats=args.s0_stats,
                    seed=1000 * i + c + 100_000 * args.s0_seed).to(dev).eval()
                x_c = torch.from_numpy(X[:, c, :]).float()[:, None, :].to(dev)  # (R, 1, L)
                feats.append(bank(x_c, n_tr))
        if static is not None:
            feats.append(torch.from_numpy(static).to(dev).reshape(feats[0].shape[:-1] + (-1,)))
        feats = torch.cat(feats, -1)
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        # Member 0 identity; others also shuffle columns and class ids (as on UCR).
        col = np.arange(feats.shape[-1]) if i == 0 else rng.permutation(feats.shape[-1])
        cls = np.arange(n_cls) if i == 0 else rng.permutation(n_cls)
        cls_t = torch.from_numpy(cls).to(dev)
        x_i = feats[..., torch.from_numpy(col).to(dev)]
        # Test rows never attend to each other: chunk them (train rows repeated) to bound memory.
        parts = []
        for a in range(n_tr, x_i.shape[0], args.s0_test_chunk):
            x_c = torch.cat([x_i[:n_tr], x_i[a:a + args.s0_test_chunk]])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = TabPFNV3.forward(model, x_c, cls_t[y.long()].float(), performance_options=perf)
            parts.append(logits[:, 0, :n_cls].float())
        p = torch.softmax(torch.cat(parts), -1)[:, cls_t]
        probas.append(p.cpu().numpy())
        tp += time.perf_counter() - t0
        print(f"  member {i}: cols {feats.shape[-1]} feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
    info.update(feature_time=tf, tabpfn_time=tp, n_features=feats.shape[-1],
                n_estimators=args.s0_estimators,
                notes=f"stage0 train-free {n_f} filters/channel, diff {args.s0_diff}, stats {args.s0_stats}, "
                      f"series_norm={args.s0_series_norm}, "
                      f"miss={args.s0_miss}, gap={args.s0_gap}, seed={args.s0_seed}, bf16={use_bf16}")
    return np.mean(probas, 0)


def run_interval(Xtr, ytr, Xte, args, info):
    """Idea 1: K random (channel, window, stat) questions answered on real points only
    (NaN kept, no interpolation) -> official TabPFN-3 (own NaN handling, all columns seen).
    --iv-members members, each with its own questions; probabilities averaged."""
    from tsfm.model.intervals import STATS, STATS_EXT, interval_features, sample_questions

    Xtr, Xte = nan_pool(Xtr, args.rocket_max_len), nan_pool(Xte, args.rocket_max_len)
    info["length_used"] = Xtr.shape[-1]
    C, L = Xtr.shape[1:]
    tf = tp = 0.0
    proba = 0.0
    for i in range(args.iv_members):
        t0 = time.perf_counter()
        n_stats = len(STATS_EXT if args.iv_stats == "ext" else STATS)
        q = sample_questions(C, L, args.iv_k, np.random.default_rng(i), n_stats)
        if args.iv_sort:  # neighbouring columns = same channel, nearby windows
            o = np.lexsort((q[3], q[2] - q[1], q[1] + q[2], q[0]))
            q = tuple(a[o] for a in q)
        Ftr, Fte = interval_features(Xtr, q), interval_features(Xte, q)
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        n_q = Ftr.shape[1]
        Ftr, Fte = add_static(Ftr, Fte, args)
        clf = tabpfn(i, all_features=True, n_estimators=args.iv_estimators).fit(Ftr, ytr)
        if getattr(clf, "uses_meta", lambda: False)():  # v4 Phase 2 student: column metadata
            from tsfm.model.hybrid import interval_meta
            meta = interval_meta(q, L, np.random.default_rng(10_000 + i), Ftr.shape[1] - n_q)
            if META_SHUFFLE:
                meta[:n_q] = meta[np.random.default_rng(20_000 + i).permutation(n_q)]
            clf.set_meta(Ftr, meta)
        proba = proba + predict_proba(clf, Fte)
        tp += time.perf_counter() - t0
        print(f"  member {i}: cols {Ftr.shape[1]} nan {np.isnan(Ftr).mean():.3f} "
              f"feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
    info.update(feature_time=tf, tabpfn_time=tp, n_features=Ftr.shape[1],
                n_estimators=args.iv_members,
                notes=f"interval k={args.iv_k}, members={args.iv_members}, "
                      f"estimators={args.iv_estimators or 8}, stats={args.iv_stats}, NaN kept")
    return proba / args.iv_members


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["flat", "rocketpfn", "stage0", "interval"], required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--groups", type=int, default=10)
    p.add_argument("--kernels", type=int, default=1000)
    p.add_argument("--flat-max-cols", type=int, default=3000)
    p.add_argument("--rocket-max-len", type=int, default=2048)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--s0-filters", type=int, default=16, help="stage0: random filters per channel")
    p.add_argument("--s0-budget", type=int, default=0,
                   help="stage0: total filters split over channels, >= --s0-filters each (0 = off)")
    p.add_argument("--s0-estimators", type=int, default=8)
    p.add_argument("--s0-max-cols", type=int, default=4096)
    p.add_argument("--s0-test-chunk", type=int, default=4000)
    p.add_argument("--s0-stats", type=lambda v: tuple(int(i) for i in v.split(",")), default=None,
                   help="stage0: kept stats, indices into PPV,MPV,MIPV,LSPV (default all four)")
    p.add_argument("--s0-series-norm", action="store_true",
                   help="stage0: z-normalise each series per channel first (as aeon Rocket)")
    p.add_argument("--rocket-no-norm", action="store_true",
                   help="rocketpfn: aeon Rocket normalise=False (keep value levels)")
    p.add_argument("--s0-gap", action="store_true",
                   help="stage0: gap-aware filters on real observations only (no interpolation)")
    p.add_argument("--s0-seed", type=int, default=0, help="stage0: filter seed offset (repeats)")
    p.add_argument("--s0-diff", type=float, default=0.5, help="stage0: share of filters on the first difference")
    p.add_argument("--s0-miss", choices=["none", "stats", "full"], default="none",
                   help="stage0 missingness: stats = per-channel observed fraction / first / "
                        "last step columns; full = stats + mask and log time-gap series as "
                        "extra filtered channels")
    p.add_argument("--all-features", action="store_true",
                   help="rocketpfn: each TabPFN member sees all columns (no 200-feature cap)")
    p.add_argument("--iv-k", type=int, default=512, help="interval: random questions per member")
    p.add_argument("--iv-stats", choices=["base", "ext"], default="base",
                   help="interval: base 7 stats; ext = + q10/median/q90 + change mean/max|.|/std")
    p.add_argument("--iv-members", type=int, default=8, help="interval: members (own questions each)")
    p.add_argument("--iv-estimators", type=int, default=0,
                   help="interval: TabPFN estimators per member (0 = TabPFN default, 8)")
    p.add_argument("--iv-sort", action="store_true",
                   help="interval: order columns by (channel, window centre, length, stat)")
    p.add_argument("--no-feature-shuffle", action="store_true",
                   help="TabPFN keeps the given column order (FEATURE_SHIFT_METHOD=None)")
    p.add_argument("--max-train", type=int, default=0,
                   help="stratified random subsample of train rows (seed 0; 0 = all)")
    p.add_argument("--tag", default="", help="suffix for method name / output files")
    p.add_argument("--student", default=None,
                   help="distilled hybrid Stage 2 checkpoint (tsfm.distill) instead of TabPFN-3")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    global STUDENT, NO_SHUFFLE
    STUDENT, NO_SHUFFLE = args.student, args.no_feature_shuffle
    name = args.method + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out) if args.out else ROOT / "results" / "pyr" / f"{name}.csv"
    if out.exists() and any(r["dataset"] == args.dataset and r["status"] == "ok"
                            for r in csv.DictReader(open(out))):
        print(f"[skip] {args.dataset} already done", flush=True)
        return 0

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                                 f1_score, roc_auc_score)

    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dataset": args.dataset, "method": name,
           "gpu_name": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    t0 = time.perf_counter()
    try:
        Xtr, ytr, Xte, yte = load(args.dataset)
        if args.max_train and len(Xtr) > args.max_train:  # context-size test
            from sklearn.model_selection import train_test_split
            Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=args.max_train, stratify=ytr,
                                              random_state=0)
        classes, ytr_i = np.unique(ytr, return_inverse=True)
        row.update(n_train=len(Xtr), n_test=len(Xte), n_channels=Xtr.shape[1],
                   length=Xtr.shape[2], n_classes=len(classes),
                   missing_frac=round(float(np.isnan(Xtr).mean()), 4))
        print(f"[data] {args.dataset} train {Xtr.shape} test {Xte.shape} classes {len(classes)} "
              f"missing {row['missing_frac']}", flush=True)
        run = {"flat": run_flat, "rocketpfn": run_rocketpfn, "stage0": run_stage0,
               "interval": run_interval}[args.method]
        proba = run(Xtr, ytr_i, Xte, args, row)
        pdir = out.parent / "probas"  # kept for threshold / calibration analysis
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez(pdir / f"{name}_{args.dataset}.npz", proba=np.asarray(proba),
                 y_test=yte, classes=classes, y_train=ytr)
        pred = classes[np.asarray(proba).argmax(1)]
        row.update(status="ok", f1_macro=f1_score(yte, pred, average="macro"),
                   accuracy=accuracy_score(yte, pred),
                   balanced_accuracy=balanced_accuracy_score(yte, pred))
        if len(classes) == 2:  # P12/P19 literature reports AUROC / AUPRC (positive = classes[1])
            pos = np.asarray(proba)[:, 1]
            row.update(auroc=roc_auc_score(yte == classes[1], pos),
                       auprc=average_precision_score(yte == classes[1], pos))
    except Exception as e:  # recorded, so the sweep continues with the next dataset
        traceback.print_exc()
        row.update(status="failed", notes=f"{type(e).__name__}: {str(e)[:200]}")
    row["total_time"] = round(time.perf_counter() - t0, 1)
    append_row(out, row)
    print(f"[{row['status']}] {args.dataset} f1={row.get('f1_macro', '')} "
          f"acc={row.get('accuracy', '')} time={row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
