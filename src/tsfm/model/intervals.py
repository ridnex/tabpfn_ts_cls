"""Random interval features on real observations only (no interpolation, NaN kept).

Each series (C, L) with NaN = not observed becomes K answers to random "questions"
(channel, window [start, end), statistic), computed on the observed points in the window:

    mean, std, min, max, last, slope (least squares vs step index), count

count is 0 for an empty window; the others are NaN there (std and slope need >= 2 points),
so "nothing measured" reaches TabPFN as NaN, which it handles natively.
"""
from __future__ import annotations

import warnings

import numpy as np

STATS = ("mean", "std", "min", "max", "last", "slope", "count")
# "ext": + quantiles and stats of the change between consecutive real observations.
STATS_EXT = STATS + ("q10", "median", "q90", "dmean", "dmaxabs", "dstd")
# "pool" (GPU only): + MultiRocket pooling stats on "value > tau" (tau = per-question TRAIN quantile of the
# sensor), over the observed points in the window: ppv share above tau, mpv mean (value - tau) over those,
# mipv mean relative position of those in the window (-1 if none), lspv longest run of consecutive
# readings above tau / readings in the window.
POOL = ("ppv", "mpv", "mipv", "lspv")
STATS_POOL = STATS + POOL
# "shape" (GPU only): + rhythm / shape stats over the observed points of the window (no filling):
#   xrate  mean-crossing rate: sign changes of (v - window mean) between consecutive readings / (n - 1)
#   acf    autocorrelation at lag k slots (k per question, log-uniform in [1, window/2]); pairs both observed
#   rchg   relative change: mean |change between consecutive readings| / std
#   ppos   peak position: (slot of the max - window start) / (window length - 1), first max
#   skew   skewness: mean((v - mean)^3) / std^3
SHAPE = ("xrate", "acf", "rchg", "ppos", "skew")
STATS_SHAPE = STATS + SHAPE
STATS_ALL = STATS_EXT + POOL + SHAPE  # name lookup by index; "pool" / "shape" questions map their index into this
# "range" (GPU only, --iv-only-stat range): (max - min) / count over the observed points; 1 reading -> 0, none -> NaN
STATS_ALL = STATS_ALL + ("range",)


def sample_questions(C: int, L: int, k: int, rng: np.random.Generator, n_stats: int = len(STATS), lmin: int = 3,
                     lens: str = "both"):
    """k random (channel, start, end, stat); window length log-uniform in [min(L, lmin), L].
    Default lmin = 3 (since 2026-12-26). lmin = 0: old rule [max(3, L/64), L] (changes only L >= 256, e.g. PAM 9 -> 3).
    Same rng draws either way.
    lens: both = [lo, L]; short = [lo, sqrt(lo L)]; long = [sqrt(lo L), L] (halves on the log scale);
    full = whole record (length L, start 0). Same number of rng draws for every option."""
    lo = min(L, lmin) if lmin > 0 else min(L, max(3, L // 64))
    a, b = {"both": (lo, L), "short": (lo, np.sqrt(lo * L)), "long": (np.sqrt(lo * L), L), "full": (L, L)}[lens]
    length = np.exp(rng.uniform(np.log(a), np.log(b), k)).round().astype(int).clip(1, L)
    start = (rng.random(k) * (L - length + 1)).astype(int)
    return rng.integers(0, C, k), start, start + length, rng.integers(0, n_stats, k)


def _changes(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(n, w) -> (n, w) change since the previous real observation, at the later one; NaN elsewhere."""
    w = v.shape[1]
    idx = np.where(m, np.arange(w), -1)
    prev = np.maximum.accumulate(idx, 1)
    prev = np.concatenate([np.full((len(v), 1), -1), prev[:, :-1]], 1)
    ok = m & (prev >= 0)
    pv = np.take_along_axis(v, prev.clip(0), 1)
    return np.where(ok, v - pv, np.nan)


def _nanquantile(v: np.ndarray, cnt: np.ndarray, q: float) -> np.ndarray:
    """Same as np.nanquantile(v, q, axis=1) (linear), but vectorised (NaN sorts last)."""
    srt = np.sort(v, 1)
    pos = (cnt - 1).clip(0) * q
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, (cnt - 1).clip(0))
    r = np.arange(len(v))
    a, b = srt[r, lo], srt[r, hi]
    out = a + (b - a) * (pos - lo)
    return np.where(cnt > 0, out, np.nan)


def _stat(v: np.ndarray, s: str) -> np.ndarray:
    """v (n, w) with NaN -> (n,) one statistic over the finite points."""
    m = np.isfinite(v)
    cnt = m.sum(1)
    if s in ("q10", "median", "q90"):
        return _nanquantile(v, cnt, {"q10": 0.1, "median": 0.5, "q90": 0.9}[s])
    if s in ("dmean", "dmaxabs", "dstd"):
        d = _changes(v, m)
        nd = np.isfinite(d).sum(1)
        if s == "dmean":
            return np.nanmean(d, 1)
        if s == "dmaxabs":
            return np.nanmax(np.abs(d), 1)
        return np.where(nd >= 2, np.nanstd(d, 1), np.nan)
    if s == "count":
        return cnt.astype(np.float32)
    if s == "mean":
        return np.nanmean(v, 1)
    if s == "std":
        return np.where(cnt >= 2, np.nanstd(v, 1), np.nan)
    if s == "min":
        return np.nanmin(v, 1)
    if s == "max":
        return np.nanmax(v, 1)
    if s == "last":
        idx = v.shape[1] - 1 - m[:, ::-1].argmax(1)
        return np.where(cnt > 0, v[np.arange(len(v)), idx], np.nan)
    # slope
    t = np.arange(v.shape[1], dtype=np.float64)
    n = cnt.clip(1)
    v0 = np.where(m, v, 0.0)
    tm = (t * m).sum(1) / n
    vm = v0.sum(1) / n
    dt = (t - tm[:, None]) * m
    var = (dt ** 2).sum(1)
    cov = (dt * (v0 - vm[:, None])).sum(1)
    return np.where((cnt >= 2) & (var > 0), cov / np.where(var > 0, var, 1), np.nan)


def interval_features(X: np.ndarray, q) -> np.ndarray:
    """X (n, C, L) with NaN -> (n, k) float32 answers to the questions q."""
    chan, start, end, stat = q
    out = np.empty((len(X), len(chan)), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN windows
        for j, (c, a, b, s) in enumerate(zip(chan, start, end, stat)):
            out[:, j] = _stat(X[:, c, a:b].astype(np.float64), STATS_EXT[s])
    return out


class IntervalPrefix:
    """Fast interval_features for the base STATS: running sums over each (row, channel) series,
    computed once and shared by every member (only the questions change between members).

    mean / std / count / slope: window sums = P[end] - P[start] (float64, values centred per
    series for a stable std); min / max: np.fmin / fmax.reduceat per channel; last: index of
    the last observed point <= t. Same answers as interval_features up to float rounding.
    """

    def __init__(self, X: np.ndarray):
        n, C, L = X.shape
        m = np.isfinite(X)
        v = np.where(m, X, 0).astype(np.float64)
        cnt = m.sum(-1, keepdims=True)
        self.mu = v.sum(-1, keepdims=True) / np.maximum(cnt, 1)
        vc = np.where(m, v - self.mu, 0.0)
        t = np.arange(L, dtype=np.float64)
        mt = m * t

        def cs(a):
            out = np.zeros(a.shape[:-1] + (L + 1,), a.dtype)
            np.cumsum(a, -1, out=out[..., 1:])
            return out

        self.c, self.s, self.ss = cs(m.astype(np.int32)), cs(vc), cs(vc * vc)
        self.st, self.t, self.tt = cs(vc * t), cs(mt), cs(mt * t)
        self.last = np.maximum.accumulate(np.where(m, np.arange(L), -1), -1)
        self.X = np.concatenate([X, np.full((n, C, 1), np.nan, X.dtype)], -1)  # pad for reduceat
        self.mu = self.mu[..., 0]

    def features(self, q) -> np.ndarray:
        chan, start, end, stat = q
        if (np.asarray(stat) >= len(STATS)).any():
            raise ValueError("IntervalPrefix supports the base STATS only")
        n = len(self.X)
        out = np.empty((n, len(chan)), np.float32)
        names = np.array(STATS)[stat]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sel = np.isin(names, ("mean", "std", "count", "slope"))
            if sel.any():
                c, a, b = chan[sel], start[sel], end[sel]
                d = lambda P: P[:, c, b] - P[:, c, a]  # noqa: E731
                k = d(self.c).astype(np.float64)
                kk = np.maximum(k, 1)
                s = d(self.s)
                mean = s / kk
                var = np.maximum(d(self.ss) / kk - mean ** 2, 0)
                tm = d(self.t) / kk
                tvar = d(self.tt) - kk * tm ** 2
                cov = d(self.st) - kk * tm * mean
                slope = np.where((k >= 2) & (tvar > 0), cov / np.where(tvar > 0, tvar, 1), np.nan)
                res = {"mean": np.where(k > 0, self.mu[:, c] + mean, np.nan),
                       "std": np.where(k >= 2, np.sqrt(var), np.nan), "count": k, "slope": slope}
                cols = np.flatnonzero(sel)
                for nm in ("mean", "std", "count", "slope"):
                    j = names[sel] == nm
                    out[:, cols[j]] = res[nm][:, j]
            j = np.flatnonzero(names == "last")
            if len(j):
                li = self.last[:, chan[j], end[j] - 1]
                val = np.take_along_axis(self.X[:, chan[j], :], li.clip(0)[..., None], -1)[..., 0]
                out[:, j] = np.where(li >= start[j], val, np.nan)
            for nm, f in (("min", np.fmin), ("max", np.fmax)):
                for c in np.unique(chan[names == nm]):
                    j = np.flatnonzero((names == nm) & (chan == c))
                    idx = np.stack([start[j], end[j]], 1).ravel()
                    out[:, j] = f.reduceat(self.X[:, c, :], idx, axis=1)[:, ::2]
        return out
