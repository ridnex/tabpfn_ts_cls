"""Random interval features for forecasting (separate from the classification `intervals.py`).

The history window ends at the forecast origin ("now"). Each question = (channel, window, stat),
answered on the real (observed) points of that window; empty window -> NaN, count -> 0.

Differences from the classification version:
- `anchor_frac` of the windows end exactly at "now" (recency); the rest start anywhere.
- weighted budget: the channel is drawn with given probabilities (e.g. 50% target channel).
- optional per-row reference / scale: level stats (mean, min, max, last) become
  (value - ref) / scale, spread stats (std, slope) become value / scale, so the columns
  live on the same scale as the residual target (y(t+h) - last) / scale.
"""
from __future__ import annotations

import warnings

import numpy as np

STATS = ("mean", "std", "min", "max", "last", "slope", "count")
LEVEL = {"mean", "min", "max", "last"}
SPREAD = {"std", "slope"}


def sample_questions(L: int, k: int, rng: np.random.Generator, channels=(0,), weights=None,
                     anchor_frac: float = 0.5, stats=STATS) -> dict:
    """k random questions on a history of length L (index L-1 = now).
    Window length log-uniform in [max(3, L/64), L]; `anchor_frac` of them end at now."""
    lo = min(L, max(3, L // 64))
    length = np.exp(rng.uniform(np.log(lo), np.log(L), k)).round().astype(int).clip(1, L)
    start = (rng.random(k) * (L - length + 1)).astype(int)
    anchored = rng.random(k) < anchor_frac
    start[anchored] = L - length[anchored]
    p = None if weights is None else np.asarray(weights, float) / np.sum(weights)
    ch = rng.choice(np.asarray(channels), k, p=p)
    stat = rng.integers(0, len(stats), k)
    return {"ch": ch, "start": start, "end": start + length, "stat": np.array(stats)[stat]}


def answer(X: np.ndarray, q: dict, ref: np.ndarray | None = None,
           scale: np.ndarray | None = None) -> np.ndarray:
    """X (n, C, L) float, NaN = unobserved -> (n, k) float32.
    ref, scale: (n, C) per-row reference level and scale (optional)."""
    n = X.shape[0]
    out = np.empty((n, len(q["ch"])), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j, (c, s, e, st) in enumerate(zip(q["ch"], q["start"], q["end"], q["stat"])):
            v = X[:, c, s:e]
            m = np.isfinite(v)
            cnt = m.sum(1)
            if st == "count":
                out[:, j] = cnt
                continue
            if st == "mean":
                a = np.nanmean(v, 1)
            elif st == "std":
                a = np.where(cnt >= 2, np.nanstd(v, 1), np.nan)
            elif st == "min":
                a = np.nanmin(v, 1)
            elif st == "max":
                a = np.nanmax(v, 1)
            elif st == "last":
                idx = v.shape[1] - 1 - np.argmax(m[:, ::-1], 1)
                a = np.where(cnt > 0, v[np.arange(n), idx], np.nan)
            elif st == "slope":  # least squares vs step index, real points only
                t = np.arange(v.shape[1], dtype=np.float64)[None, :]
                w = m.astype(np.float64)
                y = np.where(m, v, 0.0)
                sw = np.maximum(cnt, 1)
                tm = (w * t).sum(1) / sw
                ym = y.sum(1) / sw
                sxx = (w * (t - tm[:, None]) ** 2).sum(1)
                sxy = (w * (t - tm[:, None]) * (y - ym[:, None])).sum(1)
                a = np.where((cnt >= 2) & (sxx > 0), sxy / np.where(sxx > 0, sxx, 1), np.nan)
            else:
                raise ValueError(st)
            if ref is not None and st in LEVEL:
                a = a - ref[:, c]
            if scale is not None and (st in LEVEL or st in SPREAD):
                a = a / scale[:, c]
            out[:, j] = a
    return out


def last_obs(X: np.ndarray, k: int = 1):
    """(n, C, L) -> values (n, C, k) and steps-ago (n, C, k) of the k most recent real points
    (NaN if fewer than k)."""
    n, C, L = X.shape
    m = np.isfinite(X)
    vals = np.full((n, C, k), np.nan, np.float32)
    ago = np.full((n, C, k), np.nan, np.float32)
    rank = np.cumsum(m[:, :, ::-1], 2)  # 1 = most recent real point
    for r in range(1, k + 1):
        hit = m[:, :, ::-1] & (rank == r)
        has = hit.any(2)
        pos = np.argmax(hit, 2)  # steps ago
        vals[:, :, r - 1] = np.where(has, np.take_along_axis(X[:, :, ::-1], pos[..., None], 2)[..., 0], np.nan)
        ago[:, :, r - 1] = np.where(has, pos, np.nan)
    return vals, ago
