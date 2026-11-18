"""CPU (numba) version of the no-filling ("masked") Rocket of rocket_gpu.RocketGPU(masked=True).

Same loop structure as aeon's _apply_kernels (prange over series, only the channels each kernel
uses), but NaN = missing is kept: each kernel position sums only the taps on real observations,
rescaled by (taps / observed taps); positions with no observed tap are skipped for ppv and max;
a kernel with no valid position gives NaN. Same numbers as the GPU version (float64 sums).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

# fastmath without 'nnan': the NaN checks must survive
_FM = {"nsz", "arcp", "contract", "afn", "reassoc"}


@njit(parallel=True, fastmath=_FM, cache=True)
def _apply_kernels_masked(X, weights, lengths, biases, dilations, paddings, n_ch, ch_idx):
    n, _, L = X.shape
    K = len(lengths)
    out = np.empty((n, 2 * K), dtype=np.float32)
    for i in prange(n):
        a1 = 0
        a2 = 0
        for j in range(K):
            ln, d, p, nc, b = lengths[j], dilations[j], paddings[j], n_ch[j], biases[j]
            taps = nc * ln
            end = (L + p) - ((ln - 1) * d)
            n_ok = 0
            ppv = 0
            mx = -np.inf
            for t in range(-p, end):
                s = 0.0
                n_obs = 0
                idx = t
                for q in range(ln):
                    if idx > -1 and idx < L:
                        for k in range(nc):
                            v = X[i, ch_idx[a2 + k], idx]
                            if not np.isnan(v):
                                s += weights[a1 + k * ln + q] * v
                                n_obs += 1
                    idx += d
                if n_obs > 0:
                    s = s * (taps / n_obs) + b
                    n_ok += 1
                    if s > mx:
                        mx = s
                    if s > 0:
                        ppv += 1
            if n_ok > 0:
                out[i, 2 * j] = ppv / n_ok
                out[i, 2 * j + 1] = mx
            else:
                out[i, 2 * j] = np.nan
                out[i, 2 * j + 1] = np.nan
            a1 += nc * ln
            a2 += nc
    return out


def rocket_masked_cpu(X: np.ndarray, kernels) -> np.ndarray:
    """X (n, C, L) with NaN = missing; kernels = aeon Rocket(...).fit(...).kernels -> (n, 2K) float32."""
    w, ln, b, d, p, nc, ci = kernels
    return _apply_kernels_masked(np.ascontiguousarray(X, np.float64), w.astype(np.float64),
                                 ln.astype(np.int64), b.astype(np.float64), d.astype(np.int64),
                                 p.astype(np.int64), nc.astype(np.int64), ci.astype(np.int64))
