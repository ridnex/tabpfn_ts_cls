"""Parallel temporal tokens and gated, position-aligned Stage-2 attention."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from tabpfn.architectures.tabpfn_v3 import _DtypeMatchingRMSNorm


class TemporalBranch(nn.Module):
    def __init__(self, embed_dim, channels=64, gate_init=-12.0, num_gates=1):
        super().__init__()
        self.norm = _DtypeMatchingRMSNorm(embed_dim)
        self.input = nn.Linear(embed_dim, channels)
        self.convs = nn.ModuleList(nn.Conv1d(channels, channels, 3, padding=d, dilation=d)
                                   for d in (1, 2, 4, 8))
        self.output = nn.Linear(4 * channels, embed_dim)
        self.gates = nn.Parameter(torch.full((num_gates,), float(gate_init)))

    def forward(self, h):
        b, r, c, e = h.shape
        x = self.input(self.norm(h)).reshape(b * r, c, -1).transpose(1, 2)
        z = torch.cat([F.gelu(conv(x)) for conv in self.convs], dim=1)
        return self.output(z.transpose(1, 2)).reshape(b, r, c, e)


def aligned_rope(x, rope, original_length, num_cls):
    """Rotate Z with H positions, keeping pretrained CLS/H positions intact."""
    if rope is None:
        return x
    base = rope.rotate_queries_or_keys(x[..., :original_length, :])
    temporal = x[..., original_length:, :]
    padded = F.pad(temporal, (0, 0, num_cls, 0))
    temporal = rope.rotate_queries_or_keys(padded)[..., num_cls:, :]
    return torch.cat([base, temporal], dim=-2)


def gated_block(block, x, rope, gate, original_length, num_cls, readout):
    b, r, s, e = x.shape
    a = block.attention
    normalized = block.layernorm(x).reshape(b * r, s, e)
    def project(layer):
        return layer(normalized).reshape(b * r, s, a.num_heads, a.head_dim).transpose(1, 2)
    q = aligned_rope(project(a.q_projection), rope, original_length, num_cls)
    k = aligned_rope(project(a.k_projection), rope, original_length, num_cls)
    v = project(a.v_projection)
    if readout:
        q = q[..., :num_cls, :]
    # Gate keys before softmax: zero-valued tokens alone would dilute attention.
    mask = torch.cat([gate.new_zeros(original_length),
                      gate.expand(s - original_length)]).to(q.dtype)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None, None, :])
    nquery = num_cls if readout else s
    out = out.transpose(1, 2).reshape(b, r, nquery, -1)
    residual = x[:, :, :nquery] + a.out_projection(out)
    return residual + block.mlp(block.layernorm_mlp(residual))


def aggregate_parallel(aggregator, h, z, gates, recompute=False):
    b, r, c, e = h.shape
    ncls = aggregator.num_cls_tokens
    cls = aggregator.cls_tokens.expand(b, r, ncls, e).to(h.device)
    x = torch.cat([cls, h, z], dim=2)
    for i, block in enumerate(aggregator.blocks):
        args = (block, x, aggregator.rope, gates[i], ncls + c, ncls,
                i == len(aggregator.blocks) - 1)
        x = checkpoint(gated_block, *args, use_reentrant=False) if recompute else gated_block(*args)
    return aggregator.out_ln(x)
