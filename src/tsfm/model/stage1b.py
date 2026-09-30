"""Stage 1b: windowed attention across timesteps, inside each row.

Sits between TabPFN-3's Stage 1 (per-column embedding) and Stage 2 (per-row
aggregation). Each timestep attends to neighbours within +-window/2, with RoPE
so attention sees relative distance. Output projections are zero-initialised,
so at init the block is the identity and the model equals TabPFN-3.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
import torch.utils.checkpoint
from torch import nn

from tabpfn.architectures.tabpfn_v3 import MLP, RotaryEmbedding, _DtypeMatchingRMSNorm


class LocalTimeAttention(nn.Module):
    """Banded self-attention over the time axis, computed block-wise.

    The sequence is cut into blocks of `window` queries; each block attends to
    itself and its two neighbour blocks (3*window keys), masked to |i-j| <= window/2.
    Cost is O(C * window) per row instead of O(C^2).
    """

    def __init__(self, emsize: int, nhead: int, window: int, rope_base: float):
        super().__init__()
        assert emsize % nhead == 0
        self.nhead = nhead
        self.head_dim = emsize // nhead
        self.window = window
        self.q_projection = nn.Linear(emsize, emsize, bias=False)
        self.k_projection = nn.Linear(emsize, emsize, bias=False)
        self.v_projection = nn.Linear(emsize, emsize, bias=False)
        self.out_projection = nn.Linear(emsize, emsize, bias=False)
        for lin in (self.q_projection, self.k_projection, self.v_projection):
            nn.init.xavier_uniform_(lin.weight)
        nn.init.zeros_(self.out_projection.weight)
        self.rope = RotaryEmbedding(dim=self.head_dim, theta=rope_base)

    def _mask(self, C: int, nb: int, device: torch.device) -> torch.Tensor:
        """(nb, w, 3w) bool, True = attend."""
        w, half = self.window, self.window // 2
        b = torch.arange(nb, device=device)[:, None, None]
        a = torch.arange(w, device=device)[None, :, None]
        c = torch.arange(3 * w, device=device)[None, None, :]
        q_pos = b * w + a
        k_pos = (b - 1) * w + c
        in_window = (k_pos - q_pos).abs() <= half
        key_valid = (k_pos >= 0) & (k_pos < C)
        # Padded queries (q_pos >= C) are discarded; let them see padding so no
        # row is fully masked (which would give NaN).
        return in_window & (key_valid | (q_pos >= C))

    def forward(self, x_SCE: torch.Tensor) -> torch.Tensor:
        S, C, E = x_SCE.shape
        H, D, w = self.nhead, self.head_dim, self.window
        q = self.q_projection(x_SCE).view(S, C, H, D).transpose(1, 2)  # S,H,C,D
        k = self.k_projection(x_SCE).view(S, C, H, D).transpose(1, 2)
        v = self.v_projection(x_SCE).view(S, C, H, D).transpose(1, 2)
        # RoPE on absolute positions -> attention depends only on distance.
        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        nb = math.ceil(C / w)
        pad = nb * w - C
        q = F.pad(q, (0, 0, 0, pad)).view(S, H, nb, w, D)
        # Keys/values: one extra block of zeros on each side, then 3w-wide windows.
        k = F.pad(k, (0, 0, w, w + pad)).unfold(2, 3 * w, w).transpose(-1, -2)
        v = F.pad(v, (0, 0, w, w + pad)).unfold(2, 3 * w, w).transpose(-1, -2)

        mask = self._mask(C, nb, x_SCE.device)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # S,H,nb,w,D
        out = out.reshape(S, H, nb * w, D)[:, :, :C].transpose(1, 2).reshape(S, C, E)
        return self.out_projection(out)


class Stage1bBlock(nn.Module):
    """Pre-norm block: local time attention + MLP, both residual."""

    def __init__(self, emsize: int, nhead: int, window: int, rope_base: float, ff_factor: int):
        super().__init__()
        self.norm_attn = _DtypeMatchingRMSNorm(emsize)
        self.attn = LocalTimeAttention(emsize, nhead, window, rope_base)
        self.norm_mlp = _DtypeMatchingRMSNorm(emsize)
        self.mlp = MLP(emsize, emsize * ff_factor)  # output layer zero-init

    def forward(self, x_SCE: torch.Tensor) -> torch.Tensor:
        x_SCE = x_SCE + self.attn(self.norm_attn(x_SCE))
        return x_SCE + self.mlp(self.norm_mlp(x_SCE))


class Stage1b(nn.Module):
    """Stack of Stage1bBlock applied to every row of a (B, R, C, E) tensor."""

    def __init__(
        self,
        emsize: int,
        *,
        num_layers: int = 1,
        nhead: int = 8,
        window: int = 32,
        rope_base: float = 10_000,
        ff_factor: int = 2,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            Stage1bBlock(emsize, nhead, window, rope_base, ff_factor)
            for _ in range(num_layers)
        )

    def forward(self, x_BRCE: torch.Tensor, checkpoint: bool = False) -> torch.Tensor:
        B, R, C, E = x_BRCE.shape
        x = x_BRCE.reshape(B * R, C, E)
        for block in self.blocks:
            if checkpoint:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x.view(B, R, C, E)
