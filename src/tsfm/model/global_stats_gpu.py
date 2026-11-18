"""GPU (torch) version of the 4 global stats of arXiv 2602.19531 (scripts/eval_stats.py:_stats).

Per variable, from real observations only (NaN = missing), whole series:
  mean (no observation -> train mean of that variable), population std (-> 0),
  mean / population std of the change between consecutive observed values (< 2 observations -> 0).
Same numbers as the numpy version up to float rounding.
"""
from __future__ import annotations

import numpy as np
import torch


def global_stats_gpu(X: np.ndarray, global_mean: np.ndarray, device="cuda", chunk: int = 4096) -> np.ndarray:
    """X (n, C, L) -> (n, 4C) float32, columns per variable [mean, std, dmean, dstd]."""
    gm = torch.as_tensor(global_mean, dtype=torch.float64, device=device)
    out = []
    for i in range(0, len(X), chunk):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk], np.float32)).to(device).double()
        m = torch.isfinite(x)
        v = torch.where(m, x, 0.0)
        cnt = m.sum(-1)
        n = cnt.clamp(min=1)
        mean = v.sum(-1) / n
        std = (torch.where(m, v - mean[..., None], 0.0) ** 2).sum(-1).div(n).sqrt()
        mean = torch.where(cnt > 0, mean, gm[None, :])
        std = torch.where(cnt > 0, std, 0.0)
        t = torch.arange(x.shape[-1], device=x.device)
        last = torch.where(m, t, -1).cummax(-1).values                    # last observed index <= t
        prev = torch.cat([torch.full_like(last[..., :1], -1), last[..., :-1]], -1)  # < t
        ok = m & (prev >= 0)
        d = torch.where(ok, v - v.gather(-1, prev.clamp(min=0)), 0.0)
        npair = ok.sum(-1)
        k = npair.clamp(min=1)
        dmean = d.sum(-1) / k
        dstd = (torch.where(ok, d - dmean[..., None], 0.0) ** 2).sum(-1).div(k).sqrt()
        dmean = torch.where(npair > 0, dmean, 0.0)
        dstd = torch.where(npair > 0, dstd, 0.0)
        out.append(torch.stack([mean, std, dmean, dstd], -1).reshape(len(x), -1).float().cpu())
    return torch.cat(out).numpy()
