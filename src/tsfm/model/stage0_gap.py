"""Gap-aware Stage 0 (version B): random filters that only see real observations.

Same filters as `Stage0` (same seed -> same weights, biases, dilations), but no interpolation.
Input is the grid with NaN where nothing was measured. For a filter with dilation d:

    tap value at time u = kernel-weighted mean of the real points near u
                          (Gaussian in time distance, sigma = d/2); empty if none are near -> 0
    score s(t)          = sum_i w_i * tap(t + (i - 4) d) + b
    stats               = PPV, MPV, MIPV, LSPV over the observed time points only

Values are standardised with the observed train values of the channel, so an empty tap
(0) means "train mean". The difference view uses the change between consecutive real
observations, placed at the later one.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from tsfm.model.stage0 import Stage0


def _gauss(sigma: float, device) -> torch.Tensor:
    r = max(1, math.ceil(3 * sigma))
    k = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    return torch.exp(-0.5 * (k / sigma) ** 2)


class Stage0Gap(Stage0):
    def __init__(self, *args, empty_thresh: float = 1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.empty_thresh = empty_thresh

    def _masked_stats(self, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """(N, F, L) scores, (N, 1, L) 0/1 mask -> (N, F, 4) stats over observed points."""
        L = s.shape[-1]
        n = m.sum(-1).clamp_min(1)
        p = torch.sigmoid(s / self.tau) * m
        p_sum = p.sum(-1).clamp_min(1e-6)
        t = torch.linspace(0, 1, L, device=s.device)
        ppv = p.sum(-1) / n
        mpv = (F.relu(s) * p).sum(-1) / p_sum
        mipv = (p * t).sum(-1) / p_sum
        # Longest run of s > 0 counted in observed points (unobserved steps neither extend nor break).
        obs = m.bool()
        c = torch.cumsum(((s > 0) & obs).float(), -1)
        last_reset = torch.cummax(torch.where((s <= 0) & obs, c, torch.zeros_like(c)), -1).values
        lspv = (c - last_reset).amax(-1) / n
        return torch.stack([ppv, mpv, mipv, lspv], -1)

    def _gap_bank(self, v, m, w, b, log2_dil) -> torch.Tensor:
        """v (N, 1, L) standardised values (0 where unobserved), m (N, 1, L) mask -> (N, F, 4)."""
        N, _, L = v.shape
        out = v.new_empty(N, len(w), 4)
        max_dil = max(1, (L - 1) // (self.kernel_size - 1))
        for e in torch.unique(log2_dil).tolist():
            idx = (log2_dil == e).nonzero().squeeze(1)
            d = min(2 ** e, max_dil)
            g = _gauss(d / 2, v.device)[None, None]
            num = F.conv1d(v * m, g, padding=g.shape[-1] // 2)
            den = F.conv1d(m, g, padding=g.shape[-1] // 2)
            taps = torch.where(den > self.empty_thresh, num / den.clamp_min(1e-6), torch.zeros_like(num))
            s = F.conv1d(taps, w[idx, None, :], b[idx], padding="same", dilation=d)
            out[:, idx] = self._masked_stats(s, m)
        return out

    def forward(self, x_RBL: torch.Tensor, num_train: int) -> torch.Tensor:
        """(R, B, L) series with NaN = not observed -> (R, B, n_columns)."""
        R, B, L = x_RBL.shape
        with torch.autocast("cuda", enabled=False):
            x = x_RBL.float().permute(1, 0, 2).reshape(B * R, 1, L)
            m = torch.isfinite(x)
            # Difference view: change since the previous real observation, at the later one.
            idx = torch.where(m, torch.arange(L, device=x.device), torch.zeros_like(x, dtype=torch.long))
            prev_idx = torch.cummax(idx, -1).values  # last observed index at or before t
            prev_idx = torch.cat([torch.zeros_like(prev_idx[..., :1]), prev_idx[..., :-1]], -1)
            has_prev = torch.cummax(m.long(), -1).values.bool()
            has_prev = torch.cat([torch.zeros_like(has_prev[..., :1]), has_prev[..., :-1]], -1)
            x0 = torch.nan_to_num(x)
            dx = x0 - torch.gather(x0, -1, prev_idx)
            md = m & has_prev

            def standardise(v, mk):
                # Per channel, over the observed values of the train rows (rows are channel-major).
                vv, mm = v.view(B, R, L), mk.view(B, R, L)
                ref_v, ref_m = vv[:, :num_train or R], mm[:, :num_train or R]
                cnt = ref_m.sum((1, 2)).clamp_min(1)
                mu = (ref_v * ref_m).sum((1, 2)) / cnt
                sd = (((ref_v - mu[:, None, None]) ** 2) * ref_m).sum((1, 2)).div(cnt).sqrt().clamp_min(1e-6)
                z = (vv - mu[:, None, None]) / sd[:, None, None]
                return torch.where(mm, z, torch.zeros_like(z)).view(B * R, 1, L)

            mf, mdf = m.float(), md.float()
            xs = standardise(x0, m)
            dxs = standardise(dx, md) if self.n_diff else None
            nd = self.n_diff
            chunks = []
            for i in range(0, B * R, self.row_chunk):
                sl = slice(i, i + self.row_chunk)
                with torch.no_grad():
                    feats = self._gap_bank(xs[sl], mf[sl], self.w_random[nd:], self.b_random[nd:],
                                           self.log2_dil_random[nd:])
                    if nd:
                        fd = self._gap_bank(dxs[sl], mdf[sl], self.w_random[:nd], self.b_random[:nd],
                                            self.log2_dil_random[:nd])
                        feats = torch.cat([fd, feats], 1)
                chunks.append(feats[..., self.stats].flatten(1))
            feats = torch.cat(chunks)
        return feats.view(B, R, -1).permute(1, 0, 2)
