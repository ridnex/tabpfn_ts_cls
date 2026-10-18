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


def sample_questions(C: int, L: int, k: int, rng: np.random.Generator, n_stats: int = len(STATS)):
    """k random (channel, start, end, stat); window length log-uniform in [max(3, L/64), L]."""
    lo = min(L, max(3, L // 64))
    length = np.exp(rng.uniform(np.log(lo), np.log(L), k)).round().astype(int).clip(1, L)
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
