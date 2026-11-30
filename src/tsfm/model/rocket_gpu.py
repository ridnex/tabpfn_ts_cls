"""GPU (torch) version of aeon's Rocket transform: same kernels, same features (ppv, max).

The kernels come from aeon itself (`Rocket(...).fit(X).kernels`), so the features equal
aeon's CPU numbers up to rounding. Kernels are grouped by (length, dilation, padding); a
group is one GEMM: the zero-padded series are unfolded into dilated windows
(rows, C * length, out_len) and multiplied by the group's dense weights (G, C * length),
which are zero on the channels a kernel does not use. `masked=True`: no filling, only real
observations (see RocketGPU.__init__). float64 by default, like aeon's
float64 path (the >0 test for ppv is sensitive to rounding). The series are uploaded once
and reused by every group of kernels (`transform` can be called per Rocket seed).
"""
from __future__ import annotations

import numpy as np
import torch


def interpolate_gpu(X: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """= eval_pyr.interpolate on the GPU: linear interpolation between the observed points of
    each (series, channel), 0 before the first / after the last one and for empty channels.
    Same float32 result as np.interp (float64 inside). Returns a (n, C, L) float32 tensor."""
    v = torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(device).double()
    L = v.shape[-1]
    ok = torch.isfinite(v)
    t = torch.arange(L, device=v.device)
    lo = torch.where(ok, t, -1).cummax(-1).values                            # last obs <= t
    hi = torch.where(ok, t, L).flip(-1).cummin(-1).values.flip(-1)           # first obs >= t
    vz = torch.where(ok, v, 0)
    flo = vz.gather(-1, lo.clamp(min=0))
    fhi = vz.gather(-1, hi.clamp(max=L - 1))
    slope = (fhi - flo) / (hi - lo).clamp(min=1)
    out = slope * (t - lo) + flo                                             # as np.interp
    out = torch.where(ok, v, out)
    return torch.where((lo >= 0) & (hi < L), out, 0).float()


class RocketGPU:
    def __init__(self, X, device: str = "cuda", dtype=torch.float64, chunk_bytes: float = 1e9,
                 masked: bool = False):
        """X: (n, C, L) numpy array or torch tensor (e.g. from interpolate_gpu).

        masked=True: X keeps NaN for missing points and nothing is filled. Each kernel position
        sums only the taps on real observations, rescaled by (taps / observed taps) (partial
        convolution); positions with no observed tap are skipped for ppv and max. A kernel with
        no valid position gives NaN features (TabPFN handles NaN)."""
        self.n, self.C, self.L = X.shape
        self.device, self.dtype, self.chunk_bytes = torch.device(device), dtype, chunk_bytes
        self.masked = masked
        Xt = X if torch.is_tensor(X) else torch.from_numpy(np.ascontiguousarray(X))
        Xt = Xt.to(self.device, dtype)
        if masked:
            self.M = torch.isfinite(Xt).to(dtype)                                # 1 = observed
            Xt = torch.nan_to_num(Xt, nan=0.0)
        self.X = Xt

    def _windows(self, x, ln, d, p, n_out):
        """(r, C, L) -> zero-padded dilated windows (r, n_out, C*ln)."""
        x = torch.nn.functional.pad(x, (p, p))
        u = x.unfold(-1, (ln - 1) * d + 1, 1)[..., ::d]                          # (r, C, n_out, ln)
        return u.permute(0, 2, 1, 3).reshape(len(x), n_out, -1)

    def transform(self, kernels, intervals=None) -> np.ndarray:
        """intervals: optional (a, b) int arrays, one [a, b) per kernel: the kernel is used only at
        positions whose taps all lie inside [a, b) (padding never reached); ppv / max over those."""
        weights, lengths, biases, dilations, paddings, n_ch, ch_idx = kernels
        K = len(lengths)
        # dense per-kernel weights (K, C, length) + bias, unpacked from aeon's flat layout
        W, U, a1, a2 = [], [], 0, 0
        for j in range(K):
            ln, nc = int(lengths[j]), int(n_ch[j])
            w = np.zeros((self.C, ln))
            w[ch_idx[a2:a2 + nc]] = weights[a1:a1 + nc * ln].reshape(nc, ln)
            u = np.zeros((self.C, ln))
            u[ch_idx[a2:a2 + nc]] = 1.0                                          # taps the kernel uses
            W.append(w)
            U.append(u)
            a1, a2 = a1 + nc * ln, a2 + nc
        out = torch.empty(self.n, 2 * K, dtype=torch.float32, device=self.device)
        key = np.stack([lengths, dilations, paddings], 1)
        for ln, d, p in np.unique(key, axis=0):
            j = np.flatnonzero((key == (ln, d, p)).all(1))
            w = torch.as_tensor(np.stack([W[i] for i in j]), dtype=self.dtype,
                                device=self.device).reshape(len(j), -1)          # (G, C*ln)
            b = torch.as_tensor(biases[j].astype(np.float64), dtype=self.dtype, device=self.device)
            jt = torch.as_tensor(j, device=self.device)
            n_out = self.L + 2 * p - (ln - 1) * d
            pos = None
            if intervals is not None:  # (n_out, G): first tap at i - p, last at i - p + (ln - 1) * d
                st = torch.arange(n_out, device=self.device)[:, None] - int(p)
                ia = torch.as_tensor(intervals[0][j], device=self.device)
                ib = torch.as_tensor(intervals[1][j], device=self.device)
                pos = (st >= ia) & (st + (int(ln) - 1) * int(d) < ib)
            step = max(1, int(self.chunk_bytes // (self.C * ln * n_out * 8 * (4 if self.masked else 2))))
            if self.masked:
                uw = torch.as_tensor(np.stack([U[i] for i in j]), dtype=self.dtype,
                                     device=self.device).reshape(len(j), -1)     # (G, C*ln)
                taps = uw.sum(1)                                                 # nc * ln per kernel
            for r0 in range(0, self.n, step):
                s = self._windows(self.X[r0:r0 + step], ln, d, p, n_out) @ w.T  # (r, n_out, G)
                if not self.masked:
                    s = s + b
                    if pos is None:
                        out[r0:r0 + step, 2 * jt] = (s > 0).to(self.dtype).mean(1).float()
                        out[r0:r0 + step, 2 * jt + 1] = s.amax(1).float()
                        continue
                    ok = pos.expand_as(s)
                else:
                    n_obs = self._windows(self.M[r0:r0 + step], ln, d, p, n_out) @ uw.T
                    ok = n_obs > 0                                               # valid positions
                    s = s * (taps / n_obs.clamp(min=1)) + b
                    if pos is not None:
                        ok = ok & pos
                n_ok = ok.sum(1)
                ppv = (ok & (s > 0)).sum(1) / n_ok.clamp(min=1)
                mx = torch.where(ok, s, -torch.inf).amax(1)
                nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
                out[r0:r0 + step, 2 * jt] = torch.where(n_ok > 0, ppv.to(self.dtype), nan).float()
                out[r0:r0 + step, 2 * jt + 1] = torch.where(n_ok > 0, mx, nan).float()
        return out.cpu().numpy()
