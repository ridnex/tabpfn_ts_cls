"""Patch encoder: a learned replacement for TabPFN-3 Stages 0-2.

Each series is cut into overlapping patches; a linear layer embeds every patch
into TabPFN-3's token size, and a copy of TabPFN-3's own Stage 2 (CLS tokens,
RoPE over patch positions, out_ln) summarises the patches into 4 CLS vectors.
The output (B, Ri, 4, E) is exactly what Stage 3 (ICL) consumes, so Stage 3,
the label embedding and the decoder stay the pretrained ones.

The aggregator starts as a copy of the pretrained Stage 2 (see load_tspfn), so
its output is in Stage 3's "language" from step 0; only the patch embedding is new.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class PatchEncoder(nn.Module):
    def __init__(self, aggregator: nn.Module, embed_dim: int, patch_len: int = 16,
                 stride: int = 8, row_chunk: int = 1024):
        super().__init__()
        self.patch_len, self.stride, self.row_chunk = patch_len, stride, row_chunk
        self.patch_embed = nn.Linear(patch_len, embed_dim)
        # Same architecture as TabPFN-3 Stage 2; weights are copied in load_tspfn.
        self.aggregator = copy.deepcopy(aggregator)

    def patches(self, x_BRL: torch.Tensor) -> torch.Tensor:
        """(B, R, L) -> (B, R, P, patch_len). Right-pads so the tail is covered."""
        L = x_BRL.shape[-1]
        p, s = self.patch_len, self.stride
        n = max(1, -(-(max(L, p) - p) // s) + 1)  # ceil((L - p) / s) + 1
        x_BRL = F.pad(x_BRL, (0, (n - 1) * s + p - L))
        return x_BRL.unfold(-1, p, s)

    def forward(self, x_RiBL: torch.Tensor, num_train: int, recompute: bool = False) -> torch.Tensor:
        """(Ri, B, L) raw series -> (B, Ri, num_cls, E)."""
        with torch.autocast("cuda", enabled=False):
            x = x_RiBL.float()
            # Standardise with this dataset's train rows (as Stage 0): keeps relative amplitude.
            ref = x[:num_train] if num_train > 0 else x
            x = torch.nan_to_num((x - ref.mean()) / ref.std().clamp_min(1e-6))
        x_BRP = self.patches(x.permute(1, 0, 2))
        out = []
        for i in range(0, x_BRP.shape[1], self.row_chunk):
            tok = self.patch_embed(x_BRP[:, i : i + self.row_chunk])
            out.append(self.aggregator(tok, force_recompute_layer=recompute))
        return torch.cat(out, 1)
