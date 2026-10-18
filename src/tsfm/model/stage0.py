"""Stage 0: learned MultiRocket inside the model.

Turns each series (length L, any L) into a fixed-width row of pattern features,
so TabPFN-3 sees columns that mean the same thing in every row ("how much does
pattern k appear") instead of "value at timestep t".

Filters are ROCKET-style dilated convolutions. Half are frozen random (a
universal safety net, like ROCKET); half start random and are trained. Each
filter gives 4 MultiRocket statistics of its score s(t):

    PPV  = mean_t p(t)                      how often it fires
    MPV  = sum relu(s) p / sum p            how strongly (keeps amplitude)
    MIPV = sum (t/(L-1)) p / sum p          where (keeps position, relative)
    LSPV = longest run of s > 0, / L        how long (hard, no gradient)

with p(t) = sigmoid(s(t) / tau), a differentiable "fires" indicator.
Columns are filter-major: [f0 PPV, f0 MPV, f0 MIPV, f0 LSPV, f1 PPV, ...].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
import torch.utils.checkpoint
from torch import nn

N_STATS = 4


def longest_positive_run(pos: torch.Tensor) -> torch.Tensor:
    """(..., L) bool -> (...,) length of the longest run of True."""
    c = torch.cumsum(pos.to(torch.float32), -1)
    # Running count at the most recent False; run length = count since then.
    last_reset = torch.cummax(torch.where(pos, torch.zeros_like(c), c), -1).values
    return (c - last_reset).amax(-1)


class Stage0(nn.Module):
    def __init__(
        self,
        n_random: int = 64,
        n_trainable: int = 64,
        kernel_size: int = 9,
        max_log2_dilation: int = 7,
        tau: float = 0.1,
        seed: int = 0,
        row_chunk: int = 256,
        stats: tuple[int, ...] | None = None,
        diff_frac: float = 0.0,
    ):
        super().__init__()
        self.n_random, self.n_trainable = n_random, n_trainable
        self.kernel_size, self.tau, self.row_chunk = kernel_size, tau, row_chunk
        # Kept stats (indices into PPV, MPV, MIPV, LSPV); None = all four.
        self.stats = list(stats) if stats is not None else list(range(N_STATS))
        # Share of random filters applied to the first difference (MultiRocket's second view).
        self.n_diff = int(round(diff_frac * n_random))
        n = n_random + n_trainable
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(n, kernel_size, generator=g)
        w = w - w.mean(1, keepdim=True)  # ROCKET: mean-centred weights
        b = torch.rand(n, generator=g) * 2 - 1
        # Dilations 2^0..2^max spread evenly over filters, same mix in both halves.
        log2_dil = torch.arange(n) % (max_log2_dilation + 1)
        self.register_buffer("w_random", w[:n_random].clone())
        self.register_buffer("b_random", b[:n_random].clone())
        self.register_buffer("log2_dil_random", log2_dil[:n_random].clone())
        self.w_trainable = nn.Parameter(w[n_random:].clone())
        self.b_trainable = nn.Parameter(b[n_random:].clone())
        self.register_buffer("log2_dil_trainable", log2_dil[n_random:].clone())

    @property
    def n_columns(self) -> int:
        return (self.n_random + self.n_trainable) * len(self.stats)

    def _scores_to_stats(self, s: torch.Tensor) -> torch.Tensor:
        """(N, F, L) scores -> (N, F, 4) stats."""
        L = s.shape[-1]
        p = torch.sigmoid(s / self.tau)
        p_sum = p.sum(-1).clamp_min(1e-6)
        t = torch.linspace(0, 1, L, device=s.device)
        ppv = p.mean(-1)
        mpv = (F.relu(s) * p).sum(-1) / p_sum
        mipv = (p * t).sum(-1) / p_sum
        with torch.no_grad():
            lspv = longest_positive_run(s > 0) / L
        return torch.stack([ppv, mpv, mipv, lspv], -1)

    def _bank(self, x: torch.Tensor, w, b, log2_dil) -> torch.Tensor:
        """x (N, 1, L) -> (N, F, 4) for one filter bank."""
        N, _, L = x.shape
        out = x.new_empty(N, len(w), N_STATS)
        max_dil = max(1, (L - 1) // (self.kernel_size - 1))
        for e in torch.unique(log2_dil).tolist():
            idx = (log2_dil == e).nonzero().squeeze(1)
            d = min(2 ** e, max_dil)
            s = F.conv1d(x, w[idx, None, :], b[idx], padding="same", dilation=d)
            out[:, idx] = self._scores_to_stats(s)
        return out

    def forward(self, x_RBL: torch.Tensor, num_train: int) -> torch.Tensor:
        """(R, B, L) raw series -> (R, B, n_columns) pattern features."""
        R, B, L = x_RBL.shape
        with torch.autocast("cuda", enabled=False):
            x = x_RBL.float()
            # Standardise with train-row statistics of this dataset only: keeps
            # relative amplitude between rows, removes the dataset's own scale.
            def standardise(v):
                ref = v[:num_train] if num_train > 0 else v
                v = (v - ref.mean()) / ref.std().clamp_min(1e-6)
                return torch.nan_to_num(v).permute(1, 0, 2).reshape(B * R, 1, L)

            dx = standardise(F.pad(x.diff(dim=-1), (1, 0))) if self.n_diff else None
            x = standardise(x)
            nd = self.n_diff

            chunks = []
            for i in range(0, B * R, self.row_chunk):
                xc = x[i : i + self.row_chunk]
                with torch.no_grad():
                    rand = self._bank(xc, self.w_random[nd:], self.b_random[nd:],
                                      self.log2_dil_random[nd:])
                    if nd:
                        rand_d = self._bank(dx[i : i + self.row_chunk], self.w_random[:nd],
                                            self.b_random[:nd], self.log2_dil_random[:nd])
                        rand = torch.cat([rand_d, rand], 1)
                bank = (self.w_trainable, self.b_trainable, self.log2_dil_trainable)
                if self.training and torch.is_grad_enabled():
                    train = torch.utils.checkpoint.checkpoint(
                        self._bank, xc, *bank, use_reentrant=False)
                else:
                    train = self._bank(xc, *bank)
                chunks.append(torch.cat([rand, train], 1)[..., self.stats].flatten(1))  # filter-major
            feats = torch.cat(chunks)
        return feats.view(B, R, -1).permute(1, 0, 2)
