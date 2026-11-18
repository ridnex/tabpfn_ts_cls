"""Masked (no filling) GPU versions of MultiRocket and Hydra, for MASHT / TS2TabPFN baselines.

Missing points stay NaN; nothing is filled. A kernel position sums only the taps on real readings,
rescaled by (taps / observed taps) (partial convolution, as in rocket_gpu.RocketGPU(masked=True));
positions with no observed tap are skipped by every pooling op. Both transforms run on the raw series
and on the "first difference", which here is the change between consecutive REAL readings of a sensor
(placed at the later reading; NaN elsewhere), because a slot-wise difference would be almost all NaN.

MultiRocket (Tan et al. 2022; aeon defaults): the 84 MiniRocket kernels (length 9, weights -1 / 2),
dilations from aeon's _fit_dilations, alternating padding, a random channel subset per
(dilation, kernel) (1..min(C,9) channels, log-uniform), biases = low-discrepancy quantiles of the
masked convolution of one random train example; 4 pooling ops per bias: PPV, MPV, MIPV, LSPV.
n_kernels has aeon's meaning: features = 8 * (84 * (n_kernels // 84)), e.g. 6250 -> 49,728, 125 -> 672.

Hydra (Dempster et al. 2023): k = 8 kernels per group, length 9, N(0,1) weights (mean 0, abs-sum 1),
dilations 2^0 .. 2^(D-1) with D = floor(log2((L-1)/8)) + 1, padding 4*dilation, a random channel
subset per (dilation, group); at every valid position the arg-max kernel gets the max value added
("soft count") and the arg-min kernel gets +1 ("hard count") -> 2 features per kernel. Half the groups
on the raw series, half on the difference (all on raw if g = 1), as in MASHT.
No input normalisation (as our RocketPFN no-norm). float64 inside.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch


def change_series(X: np.ndarray) -> np.ndarray:
    """(n, C, L) -> change since the previous real reading of the same sensor, at the later reading."""
    obs = np.isfinite(X)
    L = X.shape[-1]
    idx = np.where(obs, np.arange(L), -1)
    prev = np.maximum.accumulate(idx, -1)
    prev = np.concatenate([np.full(prev.shape[:-1] + (1,), -1), prev[..., :-1]], -1)
    ok = obs & (prev >= 0)
    pv = np.take_along_axis(X, prev.clip(0), -1)
    return np.where(ok, X - pv, np.nan).astype(np.float32)


def _windows(x, d, p):
    """(r, C, L) -> zero-padded dilated windows (r, C, n_out, 9)."""
    x = torch.nn.functional.pad(x, (p, p))
    return x.unfold(-1, 8 * d + 1, 1)[..., ::d]


def _quantiles(n):
    return np.array([(_ * ((np.sqrt(5) + 1) / 2)) % 1 for _ in range(1, n + 1)], dtype=np.float64)


def _fit_dilations(L, n_features, max_dil=32):
    """aeon MiniRocket / MultiRocket _fit_dilations (84 kernels)."""
    nfk = n_features // 84
    true_max = min(nfk, max_dil)
    mult = nfk / true_max
    max_exp = np.log2((L - 1) / 8)
    dil, nfd = np.unique(np.logspace(0, max_exp, true_max, base=2).astype(np.int32), return_counts=True)
    nfd = (nfd * mult).astype(np.int32)
    rem, i = nfk - nfd.sum(), 0
    while rem > 0:
        nfd[i] += 1
        rem -= 1
        i = (i + 1) % len(nfd)
    return dil, nfd


class _Masked:
    def __init__(self, device="cuda", dtype=torch.float64, chunk_bytes=1e9):
        self.device, self.dtype, self.chunk_bytes = torch.device(device), dtype, chunk_bytes

    def _up(self, X):
        x = torch.as_tensor(np.ascontiguousarray(X), device=self.device, dtype=self.dtype)
        m = torch.isfinite(x).to(self.dtype)
        return torch.nan_to_num(x, nan=0.0), m


class MaskedMultiRocket(_Masked):
    W84 = None

    def __init__(self, n_kernels=6250, max_dilations_per_kernel=32, seed=0, **kw):
        super().__init__(**kw)
        self.n_kernels, self.max_dil, self.seed = n_kernels, max_dilations_per_kernel, seed
        w = -np.ones((84, 9))
        for k, c in enumerate(combinations(range(9), 3)):
            w[k, list(c)] = 2.0
        self.W = w                                                       # (84, 9)

    # ---------------------------------------------------------------- fit (one representation)
    def _fit_rep(self, X, rng):
        n, C, L = X.shape
        n_feat = max(84, self.n_kernels)
        dil, nfd = _fit_dilations(L, n_feat, self.max_dil)
        nfk = nfd.sum()
        quant = _quantiles(84 * nfk)
        x_all, m_all = self._up(X)
        W = torch.as_tensor(self.W, device=self.device, dtype=self.dtype)
        params, qi = [], 0
        for di, (d, f) in enumerate(zip(dil, nfd)):
            p = (8 * int(d)) // 2
            chans = []
            for k in range(84):
                nc = int(2 ** rng.uniform(0, np.log2(min(C, 9) + 1)))
                chans.append(rng.choice(C, min(nc, C), replace=False))
            S = np.zeros((84, C))
            for k, c in enumerate(chans):
                S[k, c] = 1.0
            pad = np.array([((di + k) % 2) == 0 for k in range(84)])
            # biases: masked conv of one random train example per kernel (first one with valid positions)
            ex = rng.integers(0, n, 84)
            St = torch.as_tensor(S, device=self.device, dtype=self.dtype)
            b = np.zeros((84, f))
            for k in range(84):
                for e in [ex[k]] + list(rng.integers(0, n, 20)):
                    s, ok = self._conv(x_all[e:e + 1], m_all[e:e + 1], W[k:k + 1], St[k:k + 1], int(d), p,
                                       torch.as_tensor(pad[k:k + 1], device=self.device))
                    v = s[0, 0][ok[0, 0]]
                    if len(v):
                        b[k] = np.quantile(v.cpu().numpy(), quant[qi + k * f: qi + (k + 1) * f])
                        break
            qi += 84 * f
            params.append(dict(d=int(d), p=p, S=S, pad=pad, b=b))
        return params

    def _conv(self, x, m, W, S, d, p, pad):
        """x, m (r, C, L); W (K, 9); S (K, C) channel subsets; pad (K,) bool.
        -> masked conv (r, K, n_out) and valid mask (r, K, n_out)."""
        xw, mw = _windows(x, d, p), _windows(m, d, p)                    # (r, C, n_out, 9)
        per = torch.einsum("rcot,kt->rkco", xw, W)                        # per channel
        s = torch.einsum("rkco,kc->rko", per, S)
        obs = torch.einsum("rco,kc->rko", mw.sum(-1), S)                  # observed taps
        taps = 9 * S.sum(1)[None, :, None]
        ok = obs > 0
        n_out = s.shape[-1]
        o = torch.arange(n_out, device=self.device)
        inner = (o >= p) & (o < n_out - p)                                # no padding -> interior only
        ok = ok & (pad[:, None] | inner[None])[None]                       # (r, K, n_out)
        return s * (taps / obs.clamp(min=1)), ok

    def fit(self, Xtr):
        rng = np.random.default_rng(self.seed)
        self.reps = [self._fit_rep(Xtr, rng), self._fit_rep(change_series(Xtr), rng)]
        return self

    # ---------------------------------------------------------------- transform
    def transform(self, X) -> np.ndarray:
        outs = []
        W = torch.as_tensor(self.W, device=self.device, dtype=self.dtype)
        for rep, Xr in zip(self.reps, (X, change_series(X))):
            x_all, m_all = self._up(Xr)
            n, C, L = Xr.shape
            for P in rep:
                f = P["b"].shape[1]
                S = torch.as_tensor(P["S"], device=self.device, dtype=self.dtype)
                pad = torch.as_tensor(P["pad"], device=self.device)
                b = torch.as_tensor(P["b"], device=self.device, dtype=self.dtype)       # (84, f)
                n_out = L
                per_row = C * n_out * 84 * 8 * 3 + 84 * f * n_out * 8 * 4
                step = max(1, int(self.chunk_bytes // per_row))
                feats = []
                for r0 in range(0, n, step):
                    s, ok = self._conv(x_all[r0:r0 + step], m_all[r0:r0 + step], W, S, P["d"], P["p"], pad)
                    feats.append(self._pool(s, ok, b))
                outs.append(torch.cat(feats, 0))                         # (n, 84*f*4)
        return torch.cat(outs, 1).float().cpu().numpy()

    def _pool(self, s, ok, b):
        """s, ok (r, 84, n_out); b (84, f) -> (r, 84*f*4): PPV, MPV, MIPV, LSPV over valid positions."""
        z = s[:, :, None, :] - b[None, :, :, None]                       # (r, 84, f, n_out)
        okf = ok[:, :, None, :]
        pos = (z > 0) & okf
        nv = okf.sum(-1)
        npos = pos.sum(-1)
        nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
        ppv = npos / nv.clamp(min=1)
        mpv = torch.where(pos, z, 0).sum(-1) / npos.clamp(min=1)
        t = torch.arange(z.shape[-1], device=self.device, dtype=self.dtype)
        mipv = torch.where(npos > 0, (pos * t).sum(-1) / npos.clamp(min=1), torch.full_like(ppv, -1.0))
        # longest stretch of positive values; invalid positions neither count nor break a stretch
        cp = torch.cumsum(pos.to(self.dtype), -1)
        reset = okf & ~(z > 0)
        last = torch.cummax(torch.where(reset, cp, torch.zeros_like(cp)), -1).values
        lspv = (cp - last).amax(-1)
        f = torch.stack([ppv, mpv, mipv, lspv], -1)                       # (r, 84, f, 4)
        f = torch.where((nv > 0)[..., None], f, nan)
        return f.reshape(len(s), -1)


class MaskedHydra(_Masked):
    def __init__(self, n_groups=64, k=8, seed=0, **kw):
        super().__init__(**kw)
        self.g, self.k, self.seed = n_groups, k, seed

    @staticmethod
    def groups_for_budget(budget, L, k=8):
        D = int(np.floor(np.log2((L - 1) / 8))) + 1
        return max(1, budget // (2 * k * D))

    def fit(self, Xtr):
        n, C, L = Xtr.shape
        rng = np.random.default_rng(self.seed)
        D = int(np.floor(np.log2((L - 1) / 8))) + 1
        g_diff = self.g // 2 if self.g > 1 else 0
        self.D, self.C = D, C
        self.par = []
        for di in range(D):
            for gi in range(self.g):
                nc = int(2 ** rng.uniform(0, np.log2(min(C, 9) + 1)))
                ch = rng.choice(C, min(nc, C), replace=False)
                w = rng.normal(size=(self.k, len(ch), 9))
                w -= w.mean(-1, keepdims=True)
                w /= np.abs(w).sum(-1, keepdims=True)
                self.par.append(dict(d=2 ** di, ch=ch, w=w, diff=gi >= self.g - g_diff))
        return self

    def transform(self, X) -> np.ndarray:
        n, C, L = X.shape
        reps = [self._up(X), self._up(change_series(X))]
        out = torch.empty(n, len(self.par) * self.k * 2, dtype=torch.float32, device=self.device)
        per_row = C * L * 9 * 8 * (4 * self.D + 4)                      # cached windows of all dilations
        step = max(1, int(self.chunk_bytes // per_row))
        for r0 in range(0, n, step):
            cache = {}
            for j, P in enumerate(self.par):
                key = (P["diff"], P["d"])
                if key not in cache:
                    x, m = reps[int(P["diff"])]
                    p = 4 * P["d"]
                    cache[key] = (_windows(x[r0:r0 + step], P["d"], p), _windows(m[r0:r0 + step], P["d"], p))
                xw, mw = cache[key]
                ch = torch.as_tensor(P["ch"], device=self.device)
                w = torch.as_tensor(P["w"], device=self.device, dtype=self.dtype)        # (k, c, 9)
                s = torch.einsum("rcot,kct->rko", xw[:, ch], w)
                obs = mw[:, ch].sum((1, -1))                                             # (r, n_out)
                s = s * (9 * len(P["ch"]) / obs.clamp(min=1))[:, None]
                ok = obs > 0
                mx, imx = s.max(1)
                imn = s.argmin(1)
                kk = torch.arange(self.k, device=self.device)[None, :, None]
                soft = (torch.where(ok[:, None] & (imx[:, None] == kk), mx[:, None], 0)).sum(-1)
                hard = (ok[:, None] & (imn[:, None] == kk)).sum(-1).to(self.dtype)
                nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
                any_ok = ok.any(-1, keepdim=True)
                c0 = j * self.k * 2
                out[r0:r0 + step, c0:c0 + self.k] = torch.where(any_ok, soft, nan).float()
                out[r0:r0 + step, c0 + self.k:c0 + 2 * self.k] = torch.where(any_ok, hard, nan).float()
        return out.cpu().numpy()
