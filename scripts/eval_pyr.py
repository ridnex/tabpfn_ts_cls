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


def stat_add(spec: str) -> int:
    """'+q10' -> index in STATS_ALL of one extra stat (q10, median, q90, dmean, dmaxabs, dstd) added to the 7."""
    from tsfm.model.intervals import STATS, STATS_ALL, STATS_EXT
    name = spec[1:].strip()
    assert spec.startswith("+") and name in STATS_EXT[len(STATS):], \
        f"bad --iv-stat-set {spec}, add one of {STATS_EXT[len(STATS):]}"
    return STATS_ALL.index(name)


def stat_set(spec: str) -> np.ndarray:
    """'mean,max' -> indices of those base stats; '-slope' -> all base stats except slope."""
    from tsfm.model.intervals import STATS
    names = [x.strip() for x in spec.split(",") if x.strip()]
    assert names and all(n.lstrip("-") in STATS for n in names), f"bad --iv-stat-set {spec}, stats are {STATS}"
    if all(n.startswith("-") for n in names):
        drop = {n[1:] for n in names}
        names = [n for n in STATS if n not in drop]
    else:
        assert not any(n.startswith("-") for n in names), "--iv-stat-set: mix of keep and drop names"
    return np.array([STATS.index(n) for n in names])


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


def tabpfn(seed: int, all_features: bool = False, n_estimators: int = 0, autoscale: bool = True):
    """TabPFN-3 defaults. `all_features`: lift the 200-features-per-estimator cap so
    every member sees every column (no feature subsampling). With STUDENT set, the
    distilled hybrid Stage 2 checkpoint is loaded instead (same preprocessing).
    `n_estimators` > 0 overrides TabPFN's default (8) estimators per classifier."""
    from tabpfn import TabPFNClassifier
    kw = {}
    if n_estimators > 0:
        kw["n_estimators"] = n_estimators
    if not autoscale:  # keep exactly n_estimators (TabPFN would raise it to cover all columns at 200/estimator)
        kw["auto_scale_n_estimators"] = False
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


def single_channel(kernels, n_channels: int, seed: int):
    """aeon Rocket kernels -> one channel per kernel (no channel mixing). Length, bias, dilation and padding
    kept; weights = the kernel's first channel block (already mean-centred by aeon); the channel is drawn
    uniformly at random (rng seed 50_000 + seed)."""
    w, ln, b, dil, pad, nch, _ = kernels
    st = np.concatenate([[0], np.cumsum(ln.astype(np.int64) * nch)[:-1]])
    w1 = np.concatenate([w[a:a + l] for a, l in zip(st, ln)]).astype(np.float32)
    ch = np.random.default_rng(50_000 + seed).integers(0, n_channels, len(ln)).astype(np.int32)
    return w1, ln, b, dil, pad, np.ones_like(nch), ch


def kernel_intervals(kernels, L: int, seed: int):
    """One fixed random interval [a, b) per kernel, the same for every series. Length log-uniform in
    [max(span, L // 64, 3), L] (as our window sampler, but never shorter than the kernel's span
    (length - 1) * dilation + 1), start uniform. The kernel itself is unchanged."""
    _, ln, _, dil, _, _, _ = kernels
    span = (ln.astype(np.int64) - 1) * dil + 1
    lo = np.minimum(L, np.maximum(span, max(3, L // 64)))
    rng = np.random.default_rng(seed)
    length = np.exp(rng.uniform(np.log(lo), np.log(L))).round().astype(int).clip(lo, L)
    a = (rng.random(len(ln)) * (L - length + 1)).astype(int)
    return a, a + length


def combine_stats(Ftr, Fte, mode, nb=100):
    """RocketPFN columns are (ppv, max) per kernel -> ONE column per kernel. All parameters fit on train rows.
    ppv: ppv only. ab: max and ppv each ranked into nb train-quantile bins, code = bin_max * nb + bin_ppv
    (4 digits, exact in float32). pca: first principal component of train-standardised (max, ppv), sign so the
    max loading is >= 0. NaN in (a kernel saw no observation) -> NaN out."""
    Ftr, Fte = (np.asarray(F.cpu().numpy() if hasattr(F, "cpu") else F, np.float64) for F in (Ftr, Fte))
    Ptr, Mtr, Pte, Mte = Ftr[:, 0::2], Ftr[:, 1::2], Fte[:, 0::2], Fte[:, 1::2]
    if mode == "ppv":
        return Ptr.astype(np.float32), Pte.astype(np.float32)
    if mode == "ab":
        def bins(tr, te):
            btr, bte = np.full(tr.shape, np.nan), np.full(te.shape, np.nan)
            q = np.linspace(0, 1, nb + 1)[1:-1]
            for k in range(tr.shape[1]):
                col = tr[:, k][np.isfinite(tr[:, k])]
                if not col.size:
                    continue
                e = np.unique(np.quantile(col, q))
                for B, X in ((btr, tr), (bte, te)):
                    f = np.isfinite(X[:, k])
                    B[f, k] = np.searchsorted(e, X[f, k], side="right")
            return btr, bte
        (bmtr, bmte), (bptr, bpte) = bins(Mtr, Mte), bins(Ptr, Pte)
        return (bmtr * nb + bptr).astype(np.float32), (bmte * nb + bpte).astype(np.float32)
    assert mode == "pca", mode
    st = [(np.nanmean(A, 0), np.nanstd(A, 0)) for A in (Mtr, Ptr)]
    z = lambda A, m, sd: (A - m) / np.where(sd > 0, sd, 1)
    zm, zp = z(Mtr, *st[0]), z(Ptr, *st[1])
    ok = np.isfinite(zm) & np.isfinite(zp)
    n = np.maximum(ok.sum(0), 1)
    a, b, c = (np.where(ok, zm * zm, 0).sum(0) / n, np.where(ok, zm * zp, 0).sum(0) / n,
               np.where(ok, zp * zp, 0).sum(0) / n)              # 2x2 covariance [[a, b], [b, c]] per kernel
    lam = (a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b ** 2)     # largest eigenvalue
    wm, wp = np.where(np.abs(b) > 1e-12, b, np.where(a >= c, 1.0, 0.0)), np.where(np.abs(b) > 1e-12, lam - a, np.where(a >= c, 0.0, 1.0))
    nrm = np.hypot(wm, wp)
    wm, wp = wm / nrm, wp / nrm
    sgn = np.where(wm < 0, -1.0, 1.0)
    wm, wp = wm * sgn, wp * sgn
    out = lambda M, P: (wm * z(M, *st[0]) + wp * z(P, *st[1])).astype(np.float32)
    return out(Mtr, Ptr), out(Mte, Pte)


def run_rocketpfn(Xtr, ytr, Xte, args, info):
    from aeon.transformations.collection.convolution_based import Rocket

    Xtr, Xte = nan_pool(Xtr, args.rocket_max_len), nan_pool(Xte, args.rocket_max_len)
    info["length_used"] = Xtr.shape[-1]
    t0 = time.perf_counter()
    pre = None
    if args.rocket_masked:
        assert args.rocket_no_norm, "--rocket-masked: real observations only, no normalisation"
    if args.rocket_single_channel:
        assert args.rocket_gpu or args.rocket_masked, "--rocket-single-channel: GPU path only"
        info["notes"] = f"{info.get('notes', '')} single-channel kernels (1 uniform random channel each)".strip()
    if args.rocket_stats != "both" or args.rocket_intervals:
        assert args.rocket_gpu or args.rocket_masked, "--rocket-stats / --rocket-intervals: GPU path only"
    if args.rocket_stats == "max":
        info["notes"] = f"{info.get('notes', '')} max only (ppv dropped)".strip()
    if args.rocket_stats in ("ppv", "ab", "pca"):
        info["notes"] = f"{info.get('notes', '')} one column per kernel: " + {
            "ppv": "ppv only (max dropped)", "ab": "AB code = maxbin*100 + ppvbin (train quantile bins)",
            "pca": "first PC of train-standardised (max, ppv)"}[args.rocket_stats]
    if args.rocket_intervals:
        info["notes"] = f"{info.get('notes', '')} random interval per kernel".strip()
    if args.rocket_gpu or args.rocket_masked:
        # same kernels as aeon (Rocket.fit only draws them), features on the GPU: identical numbers
        import torch
        from tsfm.model.rocket_gpu import RocketGPU, interpolate_gpu
        if args.rocket_masked:  # no filling: NaN kept, kernels use real observations only
            Itr, Ite = Xtr, Xte
        else:
            Itr, Ite = interpolate_gpu(Xtr), interpolate_gpu(Xte)
        if not args.rocket_no_norm:  # aeon's per-series z-normalisation, on CPU
            from aeon.transformations.collection import Normalizer
            Itr, Ite = (Normalizer().fit_transform(I.cpu().numpy().astype(np.float64)) for I in (Itr, Ite))
        Gtr, Gte = RocketGPU(Itr, masked=args.rocket_masked), RocketGPU(Ite, masked=args.rocket_masked)
        pre = []
        for g in range(args.groups):
            k = Rocket(n_kernels=args.kernels, random_state=g + 1000 * args.rocket_seed).fit(np.zeros_like(Xtr[:1], np.float64)).kernels  # shape only
            if args.rocket_single_channel:
                k = single_channel(k, Xtr.shape[1], g)
            iv = kernel_intervals(k, Xtr.shape[-1], 60_000 + g) if args.rocket_intervals else None
            Ftr, Fte = Gtr.transform(k, iv), Gte.transform(k, iv)
            if args.rocket_stats == "max":  # columns are (ppv, max) per kernel
                Ftr, Fte = Ftr[:, 1::2], Fte[:, 1::2]
            elif args.rocket_stats in ("ppv", "ab", "pca"):
                Ftr, Fte = combine_stats(Ftr, Fte, args.rocket_stats)
            pre.append((Ftr, Fte))
        del Gtr, Gte, Itr, Ite
        torch.cuda.empty_cache()
        print(f"  gpu rocket features: {args.groups} groups in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        Xtr, Xte = interpolate(Xtr).astype(np.float64), interpolate(Xte).astype(np.float64)
    tf = time.perf_counter() - t0
    tp = 0.0
    proba, n_est = 0.0, []
    for g in range(args.groups):
        seed = g + 1000 * args.rocket_seed  # 0: matches RocketPFNClassifier(random_state=0) = 0 * 1000 + g
        t0 = time.perf_counter()
        if pre is not None:
            Ztr, Zte = pre[g]
        else:
            rocket = Rocket(n_kernels=args.kernels, normalise=not args.rocket_no_norm,
                            random_state=seed, n_jobs=args.n_jobs)
            Ztr = rocket.fit_transform(Xtr)
            Zte = rocket.transform(Xte)
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        Ztr, Zte = add_static(Ztr, Zte, args)
        clf = tabpfn(seed, args.all_features, n_estimators=args.rocket_estimators).fit(Ztr, ytr)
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


def tabpfn_v1_proba(Ftr, ytr, Fte, n_static, seed, n_conf, test_chunk=2000):
    """TabPFN v1 (2022, third_party_v1; caller puts it first on sys.path). v1 takes <= 100 columns, so the
    question columns are split into ceil(n_q / (100 - n_static)) equal chunks, each with all static columns;
    one v1 fit per chunk, probabilities averaged. v1 has no train-size cap here (overwrite_warning)."""
    from tabpfn import TabPFNClassifier
    assert not hasattr(__import__("tabpfn"), "TabPFNRegressor"), "TabPFN v3 imported, expected v1"
    n_q = Ftr.shape[1] - n_static
    st = np.arange(n_q, Ftr.shape[1])
    groups = np.array_split(np.arange(n_q), int(np.ceil(n_q / (100 - n_static))))
    import torch
    clf = TabPFNClassifier(device="cuda" if torch.cuda.is_available() else "cpu",
                           N_ensemble_configurations=n_conf, seed=seed)
    out = 0.0
    for g in groups:
        c = np.r_[g, st]
        clf.fit(Ftr[:, c], ytr, overwrite_warning=True)
        out = out + np.concatenate([clf.predict_proba(Fte[i:i + test_chunk, c])
                                    for i in range(0, len(Fte), test_chunk)])
    return out / len(groups)


def fill_series(X: np.ndarray, mode: str, mu: np.ndarray) -> np.ndarray:
    """Gap filling per (series, sensor) along the slot axis (ablation of our NaN-kept default).
    mu: (C,) train mean per sensor (0 if never observed). zero: 0. mean: mu. ffill: last observation carried
    forward, mu before the first one. linear: straight line between observations, ends held flat (first / last
    value). A sensor with no observation at all: mu (ffill / linear / mean) or 0 (zero)."""
    ok = np.isfinite(X)
    if mode == "zero":
        return np.where(ok, X, 0).astype(np.float32)
    m = np.broadcast_to(np.asarray(mu, np.float64)[None, :, None], X.shape)
    if mode == "mean":
        return np.where(ok, X, m).astype(np.float32)
    L = X.shape[-1]
    t = np.arange(L)
    prev = np.maximum.accumulate(np.where(ok, t, -1), -1)
    nxt = np.minimum.accumulate(np.where(ok, t, L)[..., ::-1], -1)[..., ::-1]
    Xz = np.where(ok, X, 0).astype(np.float64)
    vp = np.take_along_axis(Xz, prev.clip(0), -1)
    if mode == "ffill":
        return np.where(ok, X, np.where(prev >= 0, vp, m)).astype(np.float32)
    assert mode == "linear", mode
    vn = np.take_along_axis(Xz, nxt.clip(max=L - 1), -1)
    hp, hn = prev >= 0, nxt < L
    w = (t - prev) / np.maximum(nxt - prev, 1)
    out = np.where(hp & hn, vp + (vn - vp) * w, np.where(hp, vp, np.where(hn, vn, m)))
    return np.where(ok, X, out).astype(np.float32)


def run_interval(Xtr, ytr, Xte, args, info):
    """Idea 1: K random (channel, window, stat) questions answered on real points only
    (NaN kept, no interpolation) -> official TabPFN-3 (own NaN handling, all columns seen).
    --iv-members members, each with its own questions; probabilities averaged."""
    from tsfm.model.intervals import (POOL, SHAPE, STATS, STATS_EXT, STATS_POOL, STATS_SHAPE, interval_features,
                                      sample_questions)

    Xtr, Xte = nan_pool(Xtr, args.rocket_max_len), nan_pool(Xte, args.rocket_max_len)
    info["length_used"] = Xtr.shape[-1]
    C, L = Xtr.shape[1:]
    if args.iv_fill in ("zero", "mean", "ffill", "linear"):  # ablation: fill the series (train mean per sensor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mu = np.nan_to_num(np.nanmean(np.swapaxes(Xtr, 0, 1).reshape(C, -1), 1))
        Xtr, Xte = fill_series(Xtr, args.iv_fill, mu), fill_series(Xte, args.iv_fill, mu)
    tf = tp = 0.0
    proba = 0.0
    n_stats = len({"ext": STATS_EXT, "pool": STATS_POOL, "shape": STATS_SHAPE}.get(args.iv_stats, STATS))
    pool = args.iv_stats == "pool"
    shape = args.iv_stats == "shape"
    assert args.iv_gpu or not (pool or shape), "--iv-stats pool / shape need --iv-gpu"
    assert args.iv_gpu or args.iv_only_stat != "range", "--iv-only-stat range needs --iv-gpu"
    shape_x = args.iv_shape_extra
    assert not shape_x or (args.iv_gpu and not pool), "--iv-shape-extra needs --iv-gpu, not with pool"

    assert not args.iv_stat_set or (args.iv_stats == "base" and not args.iv_only_stat and not shape_x), \
        "--iv-stat-set only with base stats, not with --iv-only-stat / --iv-shape-extra"

    def questions(i):
        q = sample_questions(C, L, args.iv_k, np.random.default_rng(i + 1000 * args.iv_seed), n_stats, lmin=args.iv_lmin,
                             lens=args.iv_lens)
        if pool:  # pool stat indices 7..10 -> after the ext stats in STATS_ALL
            q = q[:3] + (np.where(q[3] >= len(STATS), q[3] + len(STATS_EXT) - len(STATS), q[3]),)
        if shape:  # shape stat indices 7..11 -> after ext + pool stats in STATS_ALL
            q = q[:3] + (np.where(q[3] >= len(STATS), q[3] + len(STATS_EXT) + len(POOL) - len(STATS), q[3]),)
        if shape_x:  # + shape_x extra questions on the 5 shape stats only (own stream: base questions unchanged)
            e = sample_questions(C, L, shape_x, np.random.default_rng(95_000 + i + 1000 * args.iv_seed), len(SHAPE))
            e = e[:3] + (e[3] + len(STATS_EXT) + len(POOL),)
            q = tuple(np.concatenate([x, y]) for x, y in zip(q, e))
        if args.iv_only_stat:  # same sensors / windows as the default draw, every question asks this one stat
            from tsfm.model.intervals import STATS_ALL
            q = q[:3] + (np.full(len(q[0]), STATS_ALL.index(args.iv_only_stat)),)
        if args.iv_stat_set and args.iv_stat_set.startswith("+"):  # 7 + one stat: same sensors / windows, each
            # question switches to the new stat with prob 1/8 (own stream) -> all 8 stats equally likely
            r = np.random.default_rng(78_000 + i + 1000 * args.iv_seed)
            q = q[:3] + (np.where(r.random(len(q[3])) < 1 / (len(STATS) + 1), stat_add(args.iv_stat_set), q[3]),)
        elif args.iv_stat_set:  # same sensors / windows; questions on a dropped stat get a random kept stat
            keep = stat_set(args.iv_stat_set)
            bad = ~np.isin(q[3], keep)
            r = np.random.default_rng(77_000 + i + 1000 * args.iv_seed)
            q = q[:3] + (np.where(bad, keep[r.integers(0, len(keep), len(q[3]))], q[3]),)
        if args.iv_sort:  # neighbouring columns = same channel, nearby windows
            o = np.lexsort((q[3], q[2] - q[1], q[1] + q[2], q[0]))
            q = tuple(a[o] for a in q)
        return q

    def choices(i):
        """Extra random choices per question (own stream, so the base questions stay the same):
        unit hours (vs slots) with prob --iv-hours-p, anchor at the end (vs start) with prob --iv-end-p."""
        r = np.random.default_rng(50_000 + i + 1000 * args.iv_seed)
        uh, ue = r.random(args.iv_k), r.random(args.iv_k)  # both always drawn -> V3 = V1 + V2 choices
        return dict(unit=uh < args.iv_hours_p, anchor=ue < args.iv_end_p)

    extra = args.iv_hours_p > 0 or args.iv_end_p > 0

    def parts(i, chan):
        """3 extra question parts (own stream; all draws always made, so ablations stay paired):
        transform with prob --iv-tr-p, filter with --iv-filt-p, compare with --iv-cmp-p."""
        r = np.random.default_rng(60_000 + i + 1000 * args.iv_seed)
        u = r.random((3, args.iv_k))
        trv, fkv, cmv = (r.integers(1, 3, args.iv_k) for _ in range(3))
        fq = r.uniform(0.1, 0.9, args.iv_k)
        c2 = (chan + r.integers(1, max(C, 2), args.iv_k)) % C
        cmp = np.where(u[2] < args.iv_cmp_p, cmv, 0)
        if C == 1:
            cmp = np.minimum(cmp, 1)  # no second sensor
        return dict(tr=np.where(u[0] < args.iv_tr_p, trv, 0), fk=np.where(u[1] < args.iv_filt_p, fkv, 0),
                    fq=fq, cmp=cmp, chan2=c2)

    xparts = args.iv_tr_p > 0 or args.iv_filt_p > 0 or args.iv_cmp_p > 0
    assert args.iv_gpu or not xparts, "--iv-tr-p / --iv-filt-p / --iv-cmp-p need --iv-gpu"
    assert not (xparts and extra), "extra parts and hours/end choices not combined"
    assert not ((pool or shape or shape_x) and (xparts or extra)), \
        "--iv-stats pool / shape / --iv-shape-extra not combined with extra parts / hours / end"
    pre, n_est = None, []
    assert args.iv_gpu or not args.iv_global_stats, "--iv-global-stats needs --iv-gpu"
    assert args.iv_gpu or not extra, "--iv-hours-p / --iv-end-p need --iv-gpu"
    assert args.iv_gpu or args.iv_ctx_drop <= 0, "--iv-ctx-drop needs --iv-gpu"
    if args.iv_gpu:  # all members' features on the GPU first, then free it for TabPFN
        import torch
        from tsfm.model.intervals_gpu import IntervalGPU
        t0 = time.perf_counter()
        tm = getattr(args, "times", None)  # (train, test) clock in hours, set by eval_raindrop*.py
        H = None if tm is None else float(np.ceil(np.nanmax(tm[0])))
        Gtr = IntervalGPU(Xtr, times=None if tm is None else tm[0], horizon=H)
        Gte = IntervalGPU(Xte, times=None if tm is None else tm[1], horizon=H)
        kw = choices if extra else (lambda i: {})
        if pool:  # per-question threshold tau = random TRAIN quantile (10..90%) of the question's sensor
            from tsfm.model.intervals_gpu import sensor_ref
            qg = sensor_ref(Xtr)["qgrid"]

            def kw(i):
                fq = np.random.default_rng(80_000 + i + 1000 * args.iv_seed).uniform(0.1, 0.9, args.iv_k)
                return dict(tau=qg[questions(i)[0], np.rint(fq * 100).astype(int)])
        if shape or shape_x:  # per-question acf lag (slots), log-uniform in [1, window length / 2] (like ROCKET dilation)
            def kw(i):
                q = questions(i)
                hi = np.maximum((q[2] - q[1]) // 2, 1)
                u = np.random.default_rng(90_000 + i + 1000 * args.iv_seed).random(len(q[0]))
                return dict(lag=np.exp(u * np.log(hi + 1)).astype(int).clip(1, hi))

        def gtr(i):  # --iv-ctx-drop: member i hides its own random share of the TRAIN observations
            if args.iv_ctx_drop <= 0:
                return Gtr
            r = np.random.default_rng(70_000 + i + 1000 * args.iv_seed)
            Xd = np.where(r.random(Xtr.shape) < args.iv_ctx_drop, np.nan, Xtr).astype(np.float32)
            return IntervalGPU(Xd, times=None if tm is None else tm[0], horizon=H)
        if xparts:
            from tsfm.model.intervals_gpu import sensor_ref
            ref = sensor_ref(Xtr)  # train only

            def feats(G, i):
                q = questions(i)
                return G.features_x(q, parts(i, q[0]), ref)
        else:
            def feats(G, i):
                return G.features(questions(i), **kw(i))
        pre = [(feats(gtr(i), i), feats(Gte, i)) for i in range(args.iv_members)]
        del Gtr, Gte
        torch.cuda.empty_cache()
        if args.iv_global_stats:  # + 4 whole-series stats per variable (arXiv 2602.19531), same for all members
            from tsfm.model.global_stats_gpu import global_stats_gpu
            with np.errstate(all="ignore"):
                gm = np.nan_to_num(np.nanmean(np.swapaxes(Xtr, 0, 1).reshape(C, -1), 1))
            Str, Ste = global_stats_gpu(Xtr, gm), global_stats_gpu(Xte, gm)
            pre = [(np.hstack([a, Str]), np.hstack([b, Ste])) for a, b in pre]
        tf = time.perf_counter() - t0
        print(f"  gpu features: {args.iv_members} members in {tf:.2f}s", flush=True)
    for i in range(args.iv_members):
        q = questions(i)
        if pre is not None:
            Ftr, Fte = pre[i]
        else:
            t0 = time.perf_counter()
            Ftr, Fte = interval_features(Xtr, q), interval_features(Xte, q)
            tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        n_q = Ftr.shape[1]
        if args.iv_fill == "featzero":  # ablation: series NaN kept, but NaN features (empty windows) -> 0
            Ftr, Fte = np.nan_to_num(np.asarray(Ftr), nan=0.0), np.nan_to_num(np.asarray(Fte), nan=0.0)
        Ftr, Fte = add_static(Ftr, Fte, args)
        if args.iv_v1:  # TabPFN v1 (max 100 cols): questions split into chunks, static in every chunk
            proba = proba + tabpfn_v1_proba(Ftr, ytr, Fte, Ftr.shape[1] - n_q, i, args.iv_estimators or 1)
            n_est.append(int(np.ceil(n_q / (100 - (Ftr.shape[1] - n_q)))))
            tp += time.perf_counter() - t0
            print(f"  member {i}: cols {Ftr.shape[1]} ({n_est[-1]} v1 chunks) nan {np.isnan(Ftr).mean():.3f} "
                  f"feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
            continue
        clf = tabpfn(i, all_features=not args.iv_tabpfn_default, n_estimators=args.iv_estimators,
                     autoscale=not args.iv_no_autoscale).fit(Ftr, ytr)
        n_est.append(int(clf.n_estimators_))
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
                      f"estimators={args.iv_estimators or 8} (used {'|'.join(map(str, n_est))}), "
                      f"stats={args.iv_stats}, lmin={args.iv_lmin or 'L/64'}, " + ("NaN kept" if args.iv_fill == "none" else f"fill={args.iv_fill}")
                      + (f", +{shape_x} shape questions" if shape_x else "")
                      + (f", only stat {args.iv_only_stat}" if args.iv_only_stat else "")
                      + (f", stat set {args.iv_stat_set}" if args.iv_stat_set else "")
                      + (f", seed {args.iv_seed}" if args.iv_seed else "")
                      + (f", hours_p {args.iv_hours_p} end_p {args.iv_end_p}"
                         f" (clock {'yes' if getattr(args, 'times', None) is not None else 'slot index'})"
                         if extra else "")
                      + (f", parts tr_p {args.iv_tr_p} filt_p {args.iv_filt_p} cmp_p {args.iv_cmp_p}" if xparts else "")
                      + (f", ctx_drop {args.iv_ctx_drop} (train obs hidden per member)" if args.iv_ctx_drop > 0 else "")
                      + (", +4 global stats/var" if args.iv_global_stats else "")
                      + (f", TabPFN v1 ({args.iv_estimators or 1} ens. config, <=100 cols/chunk, chunks averaged)"
                         if args.iv_v1 else ", TabPFN default (200-col cap)" if args.iv_tabpfn_default else ", all_features")
                      + (", no estimator auto-scaling" if args.iv_no_autoscale else ""))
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
    p.add_argument("--rocket-estimators", type=int, default=0,
                   help="rocketpfn: TabPFN estimators per group (0 = TabPFN default 8)")
    p.add_argument("--rocket-no-norm", action="store_true",
                   help="rocketpfn: aeon Rocket normalise=False (keep value levels)")
    p.add_argument("--rocket-gpu", action="store_true",
                   help="rocketpfn: interpolation + Rocket features on the GPU (aeon's kernels, same numbers)")
    p.add_argument("--rocket-masked", action="store_true",
                   help="rocketpfn: no gap filling; GPU Rocket on real observations only (partial "
                        "convolution, NaN if a kernel sees none). Needs --rocket-no-norm")
    p.add_argument("--rocket-single-channel", action="store_true",
                   help="rocketpfn: every kernel on ONE channel (uniform random), no channel mixing; GPU path")
    p.add_argument("--rocket-stats", choices=["both", "max", "ppv", "ab", "pca"], default="both",
                   help="rocketpfn: features kept per kernel; max / ppv = keep one, ab / pca = combine both (1 column per kernel; see combine_stats); GPU path")
    p.add_argument("--rocket-intervals", action="store_true",
                   help="rocketpfn: every kernel slides only inside its own fixed random interval [a, b) "
                        "(length log-uniform in [max(span, L/64, 3), L], start uniform; rng 60_000 + group); GPU path")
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
    p.add_argument("--iv-stats", choices=["base", "ext", "pool", "shape"], default="base",
                   help="interval: base 7 stats; ext = + q10/median/q90 + change mean/max|.|/std; "
                        "pool = base + MultiRocket ppv/mpv/mipv/lspv on value > tau (GPU only); "
                        "shape = base + xrate/acf/rchg/ppos/skew rhythm + shape stats (GPU only)")
    p.add_argument("--iv-shape-extra", type=int, default=0,
                   help="interval (GPU): + this many EXTRA questions on the 5 shape stats only (xrate/acf/rchg/"
                        "ppos/skew), on top of the --iv-k base questions (which stay the same as without it)")
    p.add_argument("--iv-only-stat", choices=["mean", "max", "range"], default=None,
                   help="interval: every question asks only this stat (sensors / windows as in the default draw); "
                        "range = (max - min) / count, needs --iv-gpu")
    p.add_argument("--iv-stat-set", default=None,
                   help="interval (base stats): comma list of stats to keep, e.g. 'mean' or 'mean,max', or "
                        "'-slope' = all 7 except slope, or '+q10' = all 7 plus one of q10/median/q90/dmean/dmaxabs/dstd. "
                        "Sensors / windows as in the default draw, K unchanged; questions on a dropped stat are given "
                        "a random kept stat; with '+x' each question switches to x with prob 1/8 (own stream)")
    p.add_argument("--iv-members", type=int, default=8, help="interval: members (own questions each)")
    p.add_argument("--iv-fill", choices=["none", "zero", "mean", "ffill", "linear", "featzero"], default="none",
                   help="interval ablation: fill series gaps before the questions (train mean per sensor), or featzero = NaN features -> 0")
    p.add_argument("--iv-lens", choices=["both", "short", "long", "full"], default="both",
                   help="interval: window lengths; short / long = lower / upper half of [Lmin, L] on the log scale, full = whole record")
    p.add_argument("--iv-lmin", type=int, default=3,
                   help="interval: shortest window min(L, lmin); default 3 (since 2026-12-26); 0 = old rule max(3, L/64)")
    p.add_argument("--iv-estimators", type=int, default=0,
                   help="interval: TabPFN estimators per member (0 = TabPFN default, 8)")
    p.add_argument("--iv-global-stats", action="store_true",
                   help="interval: append the 4 whole-series stats per variable (mean, std, change mean/std; GPU)")
    p.add_argument("--iv-ctx-drop", type=float, default=0.0,
                   help="interval (GPU): each member hides this random share of the train (context) observations")
    p.add_argument("--iv-tr-p", type=float, default=0.0,
                   help="interval (GPU): share of questions on a transformed series (change / gap between readings)")
    p.add_argument("--iv-filt-p", type=float, default=0.0,
                   help="interval (GPU): share of questions on readings above / below a train-quantile threshold only")
    p.add_argument("--iv-cmp-p", type=float, default=0.0,
                   help="interval (GPU): share of questions minus the same question on the previous window / another sensor")
    p.add_argument("--iv-no-autoscale", action="store_true",
                   help="interval: keep exactly --iv-estimators (TabPFN auto_scale_n_estimators=False)")
    p.add_argument("--iv-tabpfn-default", action="store_true",
                   help="interval: TabPFN fully default (keep its 200-columns-per-estimator cap + auto-scaled estimators)")
    p.add_argument("--iv-v1", action="store_true",
                   help="interval: classify with TabPFN v1 (third_party_v1) instead of TabPFN-3; "
                        "--iv-estimators = v1 ensemble configs (default 1)")
    p.add_argument("--iv-gpu", action="store_true",
                   help="interval: compute the features on the GPU (same answers, much faster)")
    p.add_argument("--rocket-seed", type=int, default=0,
                   help="rocketpfn: kernel + TabPFN seed offset (group g uses g + 1000 * rocket_seed)")
    p.add_argument("--iv-seed", type=int, default=0,
                   help="interval: question seed offset (member i uses seed i + 1000 * iv_seed)")
    p.add_argument("--iv-hours-p", type=float, default=0.0,
                   help="interval (GPU): share of questions with the window in hours (patient clock) instead of slots")
    p.add_argument("--iv-end-p", type=float, default=0.0,
                   help="interval (GPU): share of questions with the window counted back from the last observation")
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
