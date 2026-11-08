"""Hybrid attention for TabPFN-3 students (teacher weights + a few new parameters).

Stage 2 (column aggregator, per row over [4 CLS tokens, C column tokens]; blocks 0-1 use full
attention, cost ~ C^2; the last block is already a CLS-only readout):

  "local" (v1)      column queries -> 4 CLS + own chunk of `chunk` columns; no new weights.
  "inducing" (v2)   M learned inducing queries pool the columns into M landmark keys / values
                    (K_I = softmax(Q_I K^T) K, V_I = softmax(Q_I K^T) V); CLS queries -> all
                    tokens (exact), column queries -> [4 CLS keys (exact), M landmarks].
                    Cost ~ C * (2M + 4 + n_cls); does not depend on the column order. New
                    weights: `tsfm_inducing` (M, H, D) per block, in query space.

Stage 3 (24 ICL layers, rows attend to train rows, cost ~ N_train * N):

  "linear" (v2)     in all layers but `full_layers`: non-causal linear attention with a
                    Hedgehog feature map phi(x) = [softmax(x W), softmax(-x W)] per head
                    (W: D x F, identity init; separate maps for queries and keys):
                        out = phi(q) S / (phi(q) z),  S = sum_train phi(k) v^T,  z = sum_train phi(k)
                    Train rows use all kv heads, test rows kv head 0 (as the original GQA/MQA
                    path). Sums in fp32. New weights: `tsfm_phi_q` (H, D, F), `tsfm_phi_k`.
                    With `transfer=True`, frozen copies of the original projections are kept
                    and each forward stores an attention-transfer MSE (linear vs softmax output
                    on a random subset of query rows) in `model._tsfm_at` (LoLCATs-style).

Stage 1 (feature distribution embedder, per column over rows; already induced attention):

  "inducing" (v3)   `n` inducing points instead of the teacher's 128 (n = 64: nearest pairs
                    of the teacher's points averaged). New weights: `tsfm_ind1` (n, E) per block.
  "mlp"             no attention: per cell, `depth` residual MLP blocks (hidden `hidden`) on the
                    cell embedding + a per-column context from column summaries over the train
                    rows (`summary` A = mean/std of embeddings, B = + raw quantiles, C = + per-
                    class means; see MLPStage1). The 3 teacher blocks are skipped (kept in the
                    checkpoint). New weights: `feature_distribution_embedder.tsfm_mlp.*`.
                    `meta: true` (v4 Phase 2): + column metadata in the context (MetaEmbed):
                    per input column [interval stat, window start / L, length / L, channel
                    tag] (-1 = unknown: plain tables, static or derived columns), summed over
                    the 3 columns of each token. Set per forward in `model.tsfm_meta`
                    (B, C_in, 4) in model-input column order (column_sources maps raw columns
                    through TabPFN's preprocessing); StudentClassifier.set_meta does it at eval.

Config (stored in the student checkpoint under `tsfm_hybrid`):
    {"chunk": 64, "blocks": [0, 1]}                                      # v1
    {"s2": {"kind": "inducing", "n": 32, "blocks": [0, 1]},
     "s3": {"kind": "linear", "full_layers": [3, 7, 11, 15, 19, 23], "feat": 64}}   # v2
    {"s1": {"kind": "inducing", "n": 64}, "s2": ..., "s3": ...}                  # v3 (v2 + Stage 1)
    {"s1": {"kind": "mlp", "depth": 1, "hidden": 256, "summary": "A"}}           # attention-free Stage 1
    {"s1": {"kind": "mlp", "depth": 3, "hidden": 256, "summary": "AB"}, "s3": ...}  # v4 (S2 original)
    {"s1": {"kind": "mlp", "depth": 3, "hidden": 256, "summary": "AB", "attn": 16}}   # v5 (+ attention)

    set_hybrid(model, cfg)               # per model instance; a teacher copy stays original
    save_student(model, "student.ckpt")  # TabPFN checkpoint (+ new weights in `tsfm_extra`)
    student_classifier()                 # TabPFNClassifier that applies both after fit
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torch.utils.checkpoint
from tabpfn.architectures import tabpfn_v3 as v3
from tabpfn.architectures.shared.scaled_dot_product_attention import scaled_dot_product_attention

from tsfm.model.intervals import STATS_EXT

DEFAULT_BASE_CKPT = "/ibex/user/zharkyy/tabpfn_models/tabpfn-v3-classifier-v3_default.ckpt"
_ORIG_FORWARD = v3.Attention.forward
_ORIG_ICL_FORWARD = v3.ICLAttention.forward
_ORIG_INDUCED = v3.InducedSelfAttentionBlock._induced_attention
# TSFM_LINEAR_FP16=1: Stage 3 linear attention in fp16 on GPU (mean instead of sum, fp32 only to
# add up chunks of train rows); default fp32, as trained.
LINEAR_FP16 = os.environ.get("TSFM_LINEAR_FP16") == "1"
FP16_CHUNK = 512  # train rows per fp16 partial sum (keeps each partial far below the fp16 max)
AT_ROWS = 256  # query rows per partition (train / test) for the attention-transfer loss


# ---------------------------------------------------------------- Stage 2

def _qkv(attn: v3.Attention, x_BSE: torch.Tensor, rope):
    B, S, _ = x_BSE.shape
    H, D = attn.num_heads, attn.head_dim
    q = attn.q_projection(x_BSE).view(B, S, H, D)
    k = attn.k_projection(x_BSE).view(B, S, H, D)
    v = attn.v_projection(x_BSE).view(B, S, H, D)
    if rope is not None:  # full-sequence positions, exactly as the original
        q = rope.rotate_queries_or_keys(q.transpose(1, 2)).transpose(1, 2)
        k = rope.rotate_queries_or_keys(k.transpose(1, 2)).transpose(1, 2)
    return q, k, v


def local_attention(attn: v3.Attention, x_BSE: torch.Tensor, rope, n_cls: int, chunk: int,
                    force: bool = False) -> torch.Tensor:
    """Block-local + CLS version of v3.Attention.forward for x = [CLS (n_cls), columns]."""
    B, S, _ = x_BSE.shape
    C = S - n_cls
    if C <= chunk and not force:
        return _ORIG_FORWARD(attn, x_BSE, rope=rope)
    H, D = attn.num_heads, attn.head_dim
    q, k, v = _qkv(attn, x_BSE, rope)

    outs = [scaled_dot_product_attention(q[:, :n_cls], k, v)]  # CLS: global
    k_cls, v_cls = k[:, :n_cls], v[:, :n_cls]

    def chunks(a: int, n: int, w: int) -> torch.Tensor:
        """Columns a .. a+n*w as n chunks of w, each attending to [CLS, own chunk]."""
        def fold(t):  # (B, n*w, H, D) -> (B*n, w, H, D)
            return t.reshape(B * n, w, H, D)

        def with_cls(t_cls, t):
            rep = t_cls[:, None].expand(B, n, n_cls, H, D).reshape(B * n, n_cls, H, D)
            return torch.cat([rep, fold(t)], 1)
        sl = slice(n_cls + a, n_cls + a + n * w)
        o = scaled_dot_product_attention(fold(q[:, sl]), with_cls(k_cls, k[:, sl]),
                                         with_cls(v_cls, v[:, sl]))
        return o.reshape(B, n * w, H, D)

    n_full, rem = divmod(C, chunk)
    if n_full:
        outs.append(chunks(0, n_full, chunk))
    if rem:
        outs.append(chunks(n_full * chunk, 1, rem))
    out = torch.cat(outs, 1).reshape(B, S, H * D)
    return attn.out_projection(out)


def inducing_attention(attn: v3.Attention, x_BSE: torch.Tensor, rope, n_cls: int,
                       force: bool = False) -> torch.Tensor:
    """Landmark version of v3.Attention.forward for x = [CLS (n_cls), columns]."""
    B, S, _ = x_BSE.shape
    ind = attn.tsfm_inducing  # (M, H, D) queries
    M, H, D = ind.shape
    if S - n_cls <= M and not force:  # small tables: the original is cheaper and exact
        return _ORIG_FORWARD(attn, x_BSE, rope=rope)
    q, k, v = _qkv(attn, x_BSE, rope)
    k_col, v_col = k[:, n_cls:], v[:, n_cls:]
    q_ind = ind.to(q.dtype).unsqueeze(0).expand(B, M, H, D)
    k_lm = scaled_dot_product_attention(q_ind, k_col, k_col)  # (B, M, H, D) pooled keys
    v_lm = scaled_dot_product_attention(q_ind, k_col, v_col)  # pooled values
    o_cls = scaled_dot_product_attention(q[:, :n_cls], k, v)  # CLS: exact, global
    o_col = scaled_dot_product_attention(q[:, n_cls:], torch.cat([k[:, :n_cls], k_lm], 1),
                                         torch.cat([v[:, :n_cls], v_lm], 1))
    return attn.out_projection(torch.cat([o_cls, o_col], 1).reshape(B, S, H * D))


def _dispatch(self, x_BSE, rope=None):
    cfg = getattr(self, "_hybrid", None)
    if cfg is None:
        return _ORIG_FORWARD(self, x_BSE, rope=rope)
    if cfg[0] == "inducing":
        return inducing_attention(self, x_BSE, rope, cfg[1])
    return local_attention(self, x_BSE, rope, cfg[1], cfg[2])


# ---------------------------------------------------------------- Stage 3

def _fp16(x: torch.Tensor) -> bool:
    return LINEAR_FP16 and x.is_cuda


def phi(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Hedgehog feature map per head: x (B, R, H, D), w (H, D, F) -> (B, R, H, 2F), fp32 (fp16)."""
    dt = torch.float16 if _fp16(x) else torch.float32
    z = torch.einsum("brhd,hdf->brhf", x.to(dt), w.to(dt))
    return torch.cat([z.softmax(-1), (-z).softmax(-1)], -1)


def linear_attend(fq: torch.Tensor, fk: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Non-causal linear attention: fq (B, R, H, F), fk (B, N, H, F), v (B, N, H, D) -> (B, R, H, D)."""
    if not _fp16(fq):
        s = torch.einsum("bnhf,bnhd->bhfd", fk, v.float())
        z = fk.sum(1)  # (B, H, F)
        num = torch.einsum("brhf,bhfd->brhd", fq, s)
        den = torch.einsum("brhf,bhf->brh", fq, z).clamp_min(1e-6)
        return num / den[..., None]
    # fp16: partial sums over chunks of FP16_CHUNK train rows (fp16), added in fp32, then the
    # mean (S/N, z/N: N cancels in num/den) goes back to fp16 for the per-row readout
    B, N, H, F_ = fk.shape
    pad = -N % FP16_CHUNK
    fk16, v16 = fk.half(), v.half()
    if pad:
        fk16 = F.pad(fk16, (0, 0, 0, 0, 0, pad))
        v16 = F.pad(v16, (0, 0, 0, 0, 0, pad))
    nc = (N + pad) // FP16_CHUNK
    s = torch.einsum("bcnhf,bcnhd->bchfd", fk16.reshape(B, nc, FP16_CHUNK, H, F_),
                     v16.reshape(B, nc, FP16_CHUNK, H, -1)).float().sum(1) / N
    z = fk.float().sum(1) / N
    num = torch.einsum("brhf,bhfd->brhd", fq.half(), s.half())
    den = torch.einsum("brhf,bhf->brh", fq.half(), z.half())
    return num.float() / den.float().clamp_min(1e-6)[..., None]


def _icl_linear(self, x_BRE, single_eval_pos, *, cached_kv=None, return_kv=False):
    if cached_kv is not None or return_kv:
        raise NotImplementedError("linear ICL attention has no KV-cache path (fit_mode='fit_with_cache')")
    B, R, _ = x_BRE.shape
    H, D = self.num_heads, self.head_dim
    N = R if single_eval_pos is None else single_eval_pos
    assert self.num_kv_heads == H, "linear path expects full kv heads for train rows"
    q = self.q_projection(x_BRE).view(B, R, H, D)
    if self.softmax_scaling_layer is not None:
        q = self.softmax_scaling_layer(q, N)
    k = self.k_projection(x_BRE[:, :N]).view(B, N, H, D)
    v = self.v_projection(x_BRE[:, :N]).view(B, N, H, D)
    with torch.autocast("cuda", enabled=False):
        fq = phi(q, self.tsfm_phi_q)
        fk = phi(k, self.tsfm_phi_k)
        if self.num_kv_heads_test is not None and N < R:
            nt = self.num_kv_heads_test
            assert nt == 1, "test rows: one kv head shared by all query heads"
            out_tr = linear_attend(fq[:, :N], fk, v)
            out_te = linear_attend(fq[:, N:], fk[:, :, :1].expand(-1, -1, H, -1),
                                   v[:, :, :1].expand(-1, -1, H, -1))
            out = torch.cat([out_tr, out_te], 1)
        else:
            out = linear_attend(fq, fk, v)
    result = self.out_projection(out.to(x_BRE.dtype).reshape(B, R, H * D))
    store = getattr(self, "_tsfm_at_store", None)
    if store is not None and torch.is_grad_enabled():
        store.append(_transfer_mse(self, x_BRE, N, result))
    return result, None


def _transfer_mse(self, x_BRE, N, result) -> torch.Tensor:
    """MSE(linear output, softmax output of the original projections) on random query rows."""
    B, R, _ = x_BRE.shape
    H, D = self.num_heads, self.head_dim
    idx = [torch.randint(0, N, (min(AT_ROWS, N),), device=x_BRE.device)]
    if N < R:
        idx.append(N + torch.randint(0, R - N, (min(AT_ROWS, R - N),), device=x_BRE.device))
    with torch.no_grad():
        xt = x_BRE[:, :N].detach()
        k = F.linear(xt, self.tsfm_ref_k).view(B, N, H, D)
        v = F.linear(xt, self.tsfm_ref_v).view(B, N, H, D)
        refs = []
        for part, ii in enumerate(idx):
            q = F.linear(x_BRE[:, ii].detach(), self.tsfm_ref_q).view(B, len(ii), H, D)
            if self.softmax_scaling_layer is not None:
                q = self.softmax_scaling_layer(q, N)
            kk, vv = (k, v) if part == 0 or self.num_kv_heads_test is None else (k[:, :, :1], v[:, :, :1])
            o = scaled_dot_product_attention(q, kk, vv).reshape(B, len(ii), H * D)
            refs.append(F.linear(o, self.tsfm_ref_o))
        ref = torch.cat(refs, 1).float()
    got = result[:, torch.cat(idx)].float()
    return ((got - ref) ** 2).mean() / ref.var().clamp_min(1e-6)


def _icl_dispatch(self, x_BRE, single_eval_pos, *, cached_kv=None, return_kv=False):
    if getattr(self, "_tsfm_linear", False):
        return _icl_linear(self, x_BRE, single_eval_pos, cached_kv=cached_kv, return_kv=return_kv)
    return _ORIG_ICL_FORWARD(self, x_BRE, single_eval_pos, cached_kv=cached_kv, return_kv=return_kv)


# ---------------------------------------------------------------- Stage 1

def _ind(blk) -> torch.Tensor:
    """Stage 1 inducing vectors of a block: `tsfm_ind1` (hybrid) or the teacher's."""
    return blk.tsfm_ind1 if getattr(blk, "_tsfm_s1", False) else blk.inducing_vectors


def _induced_dispatch(self, x_BcRE, single_eval_pos=None, cached_hidden=None, *, return_hidden=False):
    """InducedSelfAttentionBlock._induced_attention with `tsfm_ind1` (fewer inducing points)
    in place of the teacher's `inducing_vectors` (kept, so the checkpoint keys stay the same)."""
    if not getattr(self, "_tsfm_s1", False):
        return _ORIG_INDUCED(self, x_BcRE, single_eval_pos, cached_hidden, return_hidden=return_hidden)
    if cached_hidden is not None:  # from _process_col_chunk (row-chunked inference), uses _ind too
        hidden = cached_hidden.to(x_BcRE.dtype)
    else:
        Bc, R, _ = x_BcRE.shape
        N = R if single_eval_pos is None else single_eval_pos
        hidden = self.cross_attn_block1(self.tsfm_ind1.unsqueeze(0).expand(Bc, -1, -1), x_BcRE[:, :N])
    out = self.cross_attn_block2(x_BcRE, hidden)
    return (out, hidden.detach()) if return_hidden else out


def _process_col_chunk(self, *, x_grouped_chunk_BNCjG, y_col_emb_BNE, num_train):
    """TabPFNV3._process_col_chunk (inducing hidden states for row-chunked inference, large
    tables) with `_ind(blk)` in place of `blk.inducing_vectors`; otherwise the same code."""
    B, _, Cj, _ = x_grouped_chunk_BNCjG.shape
    x_emb_BNCjE = self.x_embed(x_grouped_chunk_BNCjG)
    E = x_emb_BNCjE.shape[-1]
    if y_col_emb_BNE is not None and num_train > 0:
        x_emb_BNCjE = x_emb_BNCjE + y_col_emb_BNE.unsqueeze(2)
    x_flat = x_emb_BNCjE.transpose(1, 2).contiguous().reshape(B * Cj, num_train, E)
    layers = self.feature_distribution_embedder.layers
    chunk_outputs = []
    for blk_idx, blk in enumerate(layers):
        hidden = blk.cross_attn_block1(_ind(blk).unsqueeze(0).expand(B * Cj, -1, -1), x_flat)
        chunk_outputs.append(hidden.reshape(B, Cj, -1, E))
        if blk_idx < len(layers) - 1:
            x_flat = blk.cross_attn_block2(x_flat, hidden)
    return chunk_outputs


def _merge_pairs(vecs: torch.Tensor) -> torch.Tensor:
    """Halve a set of inducing vectors: greedily pair each with its nearest unpaired one
    (cosine) and average. Merging two identical points is exact (softmax shift)."""
    v = vecs.detach().float()
    u = F.normalize(v, dim=-1)
    sim = u @ u.T
    sim.fill_diagonal_(-float("inf"))
    free = torch.ones(len(v), dtype=torch.bool, device=v.device)
    out = []
    for _ in range(len(v) // 2):
        s = sim.masked_fill(~(free[:, None] & free[None, :]), -float("inf"))
        i, j = divmod(int(s.argmax()), len(v))
        out.append((v[i] + v[j]) / 2)
        free[i] = free[j] = False
    return torch.stack(out)


QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)  # "mlp" Stage 1 summary B
N_STAT, N_CHAN = len(STATS_EXT), 64  # metadata vocabularies (+1 unknown each)
GROUP_SHIFTS = (1, 2, 4)  # token j of TabPFNV3._group_features = input columns j+1, j+2, j+4


class MetaEmbed(torch.nn.Module):
    """Column metadata (B, C, 4) [stat, start, length, channel tag; -1 unknown] -> per-token
    context (B, C, E): learned stat / channel vectors + Fourier features of the window, summed
    over the token's columns. The output projection starts at zero (no change at init)."""

    def __init__(self, E: int, n_freq: int = 8):
        super().__init__()
        self.stat = torch.nn.Embedding(N_STAT + 1, E)
        self.chan = torch.nn.Embedding(N_CHAN + 1, E)
        self.win = torch.nn.Linear(4 * n_freq, E)
        self.out = torch.nn.Linear(E, E)
        # small vectors (std 0.02): with N(0, 1) ones the metadata acted as per-column noise as
        # soon as `out` left zero (Phase 2 smokes 54813893 / 54826697 / 54844036)
        for w in (self.stat.weight, self.chan.weight, self.win.weight):
            torch.nn.init.normal_(w, std=0.02)
        torch.nn.init.zeros_(self.win.bias)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)
        self.register_buffer("freqs", torch.pi * 2.0 ** torch.arange(n_freq), persistent=False)

    def forward(self, meta_BC4: torch.Tensor) -> torch.Tensor:
        m = meta_BC4.float()
        known = m[..., 0] >= 0
        stat = torch.where(known, m[..., 0], N_STAT).long()
        chan = torch.where(m[..., 3] >= 0, m[..., 3], N_CHAN).long()
        w = m[..., 1:3, None] * self.freqs  # (B, C, 2, F)
        w = torch.cat([w.sin(), w.cos()], -1).flatten(-2) * known[..., None]
        v = self.stat(stat) + self.chan(chan) + self.win(w)
        v = sum(torch.roll(v, -sh, dims=1) for sh in GROUP_SHIFTS)
        return self.out(v)


class InducedAttn1(torch.nn.Module):
    """Small per-column inducing attention for the "mlp" Stage 1 (v5): `n` learned points pool
    the train cells of each column (cross-attention over rows, cost N x n), then every cell
    reads the n pooled vectors (cost R x n). Output projection starts at zero (identity)."""

    def __init__(self, E: int, n: int = 16, heads: int = 4):
        super().__init__()
        self.n, self.h = n, heads
        self.ind = torch.nn.Parameter(torch.randn(n, E) * 0.02)
        self.norm1, self.norm_h, self.norm2 = (torch.nn.LayerNorm(E) for _ in range(3))
        self.q1, self.kv1 = torch.nn.Linear(E, E), torch.nn.Linear(E, 2 * E)
        self.q2, self.kv2 = torch.nn.Linear(E, E), torch.nn.Linear(E, 2 * E)
        self.out = torch.nn.Linear(E, E)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def _heads(self, x):  # (M, S, E) -> (M, h, S, E / h)
        return x.unflatten(-1, (self.h, -1)).transpose(1, 2)

    def pool(self, e_BNCE: torch.Tensor) -> torch.Tensor:
        """Train cells (with the label embedding) (B, N, C, E) -> pooled (B, C, n, E)."""
        B, N, C, E = e_BNCE.shape
        x = self.norm1(e_BNCE).transpose(1, 2).reshape(B * C, N, E)
        k, v = self.kv1(x).chunk(2, -1)
        q = self.q1(self.ind).to(x.dtype).expand(B * C, -1, -1)
        o = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v))
        return o.transpose(1, 2).reshape(B, C, self.n, E)

    def read(self, x_BRCE: torch.Tensor, H_BCnE: torch.Tensor) -> torch.Tensor:
        B, R, C, E = x_BRCE.shape
        q = self.q2(self.norm2(x_BRCE)).transpose(1, 2).reshape(B * C, R, E)
        k, v = self.kv2(self.norm_h(H_BCnE.to(x_BRCE.dtype))).reshape(B * C, self.n, 2 * E).chunk(2, -1)
        o = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v))
        return self.out(o.transpose(1, 2).reshape(B, C, R, E).transpose(1, 2))


class MLPStage1(torch.nn.Module):
    """Attention-free Stage 1 on x (B, R, C, E): x + `depth` residual MLP blocks on (x, column
    context). The context is built from column summaries over the train rows (_col_summary):
        A  [mean, std] of the cell embeddings (with the label embedding)    -> Linear(2E, E)
        B  quantiles QUANTILES of the raw grouped inputs (G per cell)        -> Linear(5G, E)
        C  per class k: m_k = mean embedding (no label) - overall mean, y_k = label embedding;
           DeepSets  sum_k p_k GELU(Linear([m_k, y_k]))                       -> E
    `summary` is "A", "AB" or "ABC". fc2 starts at zero, so a new block is the identity.
    `attn` > 0 (v5): + InducedAttn1 with `attn` points before the MLP blocks (pooled vectors
    st["H"] from _col_summary)."""

    def __init__(self, E: int, depth: int, hidden: int, summary: str = "A", G: int = 3,
                 attn: int = 0):
        super().__init__()
        if attn:
            self.attn = InducedAttn1(E, attn)
        assert summary in ("A", "AB", "ABC"), summary
        self.summary = summary
        self.ctx = torch.nn.Linear(2 * E, E)
        if "B" in summary:
            self.ctx_q = torch.nn.Linear(len(QUANTILES) * G, E)
        if "C" in summary:
            self.ctx_c = torch.nn.Linear(2 * E, E)
        self.blocks = torch.nn.ModuleList(torch.nn.ModuleDict(
            {"norm": torch.nn.LayerNorm(E), "fc1": torch.nn.Linear(E, hidden),
             "fc2": torch.nn.Linear(hidden, E)}) for _ in range(depth))
        for b in self.blocks:
            torch.nn.init.zeros_(b["fc2"].weight)
            torch.nn.init.zeros_(b["fc2"].bias)

    def context(self, st: dict, dtype) -> torch.Tensor:
        ctx = self.ctx(st["A"].to(dtype))  # (B, C, E)
        if hasattr(self, "meta"):  # no metadata given: all columns unknown
            m = st.get("meta")
            if m is None:
                m = st["A"].new_full((*st["A"].shape[:2], 4), -1.0)
            ctx = ctx + self.meta(m).to(dtype)
        if "B" in self.summary:
            ctx = ctx + self.ctx_q(st["B"].to(dtype))
        if "C" in self.summary:
            m = st["m"]  # (B, K, C, E)
            h = F.gelu(self.ctx_c(torch.cat([m, st["yk"][:, :, None].expand_as(m)], -1).to(dtype)))
            ctx = ctx + (st["p"][:, :, None, None].to(dtype) * h).sum(1)
        return ctx

    def forward(self, x_BRCE: torch.Tensor, st: dict, recompute: bool = False) -> torch.Tensor:
        """`recompute`: gradient checkpointing per block (training on large tables)."""
        if hasattr(self, "attn"):
            x_BRCE = x_BRCE + self.attn.read(x_BRCE, st["H"])
        if not len(self.blocks):
            return x_BRCE
        ctx = self.context(st, x_BRCE.dtype).unsqueeze(1)  # (B, 1, C, E)
        for b in self.blocks:
            f = lambda x, c, b=b: x + b["fc2"](F.gelu(b["fc1"](b["norm"](x) + c)))  # noqa: E731
            if recompute and torch.is_grad_enabled():
                x_BRCE = torch.utils.checkpoint.checkpoint(f, x_BRCE, ctx, use_reentrant=False)
            else:
                x_BRCE = f(x_BRCE, ctx)
        return x_BRCE


def _emb_stats(e_BNCE: torch.Tensor) -> torch.Tensor:
    e = e_BNCE.float()
    return torch.cat([e.mean(1), e.std(1, unbiased=False)], -1)  # (B, C, 2E)


def _col_summary(model, xg_BRCG: torch.Tensor, num_train: int, y_col_emb_BNE, y_BN,
                 summary: str, attn: InducedAttn1 | None = None) -> dict:
    """Column summaries for MLPStage1 over the train rows of the grouped input (B, R, C, G),
    a few columns at a time (bounded memory): {"A": (B, C, 2E)}, + "B": (B, C, 5G),
    + "m": (B, K, C, E), "p": (B, K), "yk": (B, K, E) (see MLPStage1)."""
    x_tr = xg_BRCG[:, :num_train]
    B, N, C, _ = x_tr.shape
    E = model.x_embed.out_features
    step = max(1, min(64, 2**27 // max(1, N * E)))
    qi = torch.tensor([round(q * (N - 1)) for q in QUANTILES], device=x_tr.device)
    if "C" in summary:
        K = int(y_BN.max()) + 1
        oh = F.one_hot(y_BN.long(), K).float()  # (B, N, K)
        cnt = oh.sum(1)
    parts: dict[str, list] = {"A": [], "B": [], "m": [], "H": []}
    for c0 in range(0, C, step):
        g = x_tr[:, :, c0:c0 + step]
        e0 = model.x_embed(g)
        e = e0 + y_col_emb_BNE.unsqueeze(2) if y_col_emb_BNE is not None else e0
        parts["A"].append(_emb_stats(e))
        if attn is not None:
            parts["H"].append(attn.pool(e))
        if "B" in summary:  # nearest-rank quantiles (torch.quantile caps the input size)
            s = g.float().sort(1).values[:, qi]  # (B, 5, c, G)
            parts["B"].append(s.permute(0, 2, 1, 3).reshape(B, g.shape[2], -1))
        if "C" in summary:
            e0 = e0.float()
            mk = torch.einsum("bnk,bnce->bkce", oh, e0) / cnt.clamp_min(1)[:, :, None, None]
            parts["m"].append(mk - e0.mean(1, keepdim=True))
    st = {"A": torch.cat(parts["A"], 1)}
    if attn is not None:
        st["H"] = torch.cat(parts["H"], 1)
    if "B" in summary:
        st["B"] = torch.cat(parts["B"], 1)
    if "C" in summary:
        st["m"] = torch.cat(parts["m"], 2)
        st["p"] = cnt / N
        st["yk"] = model._embed_col_y(torch.arange(K, device=x_tr.device)[None].expand(B, K)).float()
    return st


_ORIG_FDE_FORWARD = v3.FeatureDistributionEmbedder.forward
_ORIG_ALL_HIDDEN = v3.TabPFNV3._compute_all_inducing_hidden
_ORIG_PREP_GROUP = v3.TabPFNV3._preprocess_and_group


def _prep_group_dispatch(self, rows_RiBC, y, num_train, scaler_cache):
    """TabPFNV3._preprocess_and_group; with the "mlp" Stage 1 it also computes the column
    summaries over all train rows once per forward (stored on the embedder, read by
    _fde_dispatch for every row chunk)."""
    out = _ORIG_PREP_GROUP(self, rows_RiBC, y, num_train, scaler_cache)
    fde = self.feature_distribution_embedder
    if getattr(fde, "_tsfm_mlp_on", False):
        assert scaler_cache is None and num_train > 0, "mlp Stage 1 has no KV-cache path"
        xg, y_col_emb, _ = out
        summary = fde.tsfm_mlp.summary
        y_BN = self._prepare_y(y, num_train, xg.shape[0]) if "C" in summary else None
        fde._tsfm_stats = _col_summary(self, xg, num_train, y_col_emb, y_BN, summary,
                                       getattr(fde.tsfm_mlp, "attn", None))
        meta = getattr(self, "tsfm_meta", None)
        if meta is not None:
            assert meta.shape[1] == xg.shape[2], f"tsfm_meta {tuple(meta.shape)} vs {xg.shape[2]} columns"
            fde._tsfm_stats["meta"] = meta.to(xg.device)
    return out


def _fde_dispatch(self, x_BRiCE, num_train_rows=None, save_peak_memory_factor=None, *,
                  force_recompute_layer=False, cached_hidden=None, return_hidden=False):
    """FeatureDistributionEmbedder.forward; the "mlp" Stage 1 uses the column summaries of this
    forward (_prep_group_dispatch), so full and row-chunked inference are the same."""
    if not getattr(self, "_tsfm_mlp_on", False):
        return _ORIG_FDE_FORWARD(self, x_BRiCE, num_train_rows, save_peak_memory_factor,
                                 force_recompute_layer=force_recompute_layer,
                                 cached_hidden=cached_hidden, return_hidden=return_hidden)
    assert not return_hidden, "mlp Stage 1 has no KV-cache path"
    return self.tsfm_mlp(x_BRiCE, self._tsfm_stats, recompute=force_recompute_layer), None


def _all_hidden_dispatch(self, dist_embedder_layers, x_grouped_BRiCG, num_train, y_col_emb_BNE,
                         col_chunk_size, *, enable_torch_compile):
    """TabPFNV3._compute_all_inducing_hidden; nothing to precompute for the "mlp" Stage 1
    (its column summaries come from _prep_group_dispatch)."""
    if not getattr(self.feature_distribution_embedder, "_tsfm_mlp_on", False):
        return _ORIG_ALL_HIDDEN(self, dist_embedder_layers, x_grouped_BRiCG, num_train, y_col_emb_BNE,
                                col_chunk_size, enable_torch_compile=enable_torch_compile)
    return []


@torch.no_grad()
def s1_sample(model, x_RBC: torch.Tensor, y: torch.Tensor, n_rows: int, n_cols: int):
    """Distillation target for the "mlp" Stage 1 (as scripts/s1_fit_check.py): the teacher
    Stage 1 (the model's own frozen original blocks) on up to n_rows train + n_rows test rows
    x n_cols random columns -> (input e (B, r, c, E), target (B, r, c, E), column summaries)."""
    fde = model.feature_distribution_embedder
    on, fde._tsfm_mlp_on = fde._tsfm_mlp_on, False  # original Stage 1 path for the target
    try:
        y = y.squeeze(-1) if y.dim() == 3 else y
        N = y.shape[0]
        xg, ycol, _ = model._preprocess_and_group(x_RBC, y, N, None)
        B, R, C, _ = xg.shape
        dev = xg.device
        xg = xg[:, :, torch.randperm(C, device=dev)[:n_cols].sort().values]
        hidden = model._compute_all_inducing_hidden(fde.layers, xg, N, ycol, 4, enable_torch_compile=False)
        tr = torch.randperm(N, device=dev)[:n_rows]
        rows = torch.cat([tr, N + torch.randperm(R - N, device=dev)[:n_rows]])
        e = model.x_embed(xg[:, rows])
        e[:, :len(tr)] = e[:, :len(tr)] + ycol[:, tr].unsqueeze(2)
        target, _ = fde(e, num_train_rows=0, cached_hidden=hidden)
        summary = fde.tsfm_mlp.summary
        y_BN = model._prepare_y(y, N, B) if "C" in summary else None
        st = _col_summary(model, xg, N, ycol, y_BN, summary, getattr(fde.tsfm_mlp, "attn", None))
    finally:
        fde._tsfm_mlp_on = on
    return e, target, st


v3.Attention.forward = _dispatch  # instances without hybrid flags behave exactly as before
v3.ICLAttention.forward = _icl_dispatch
v3.InducedSelfAttentionBlock._induced_attention = _induced_dispatch
v3.TabPFNV3._process_col_chunk = _process_col_chunk
v3.FeatureDistributionEmbedder.forward = _fde_dispatch
v3.TabPFNV3._compute_all_inducing_hidden = _all_hidden_dispatch
v3.TabPFNV3._preprocess_and_group = _prep_group_dispatch


# ---------------------------------------------------------------- config

def _init_inducing(agg, i: int, n: int) -> torch.nn.Parameter:
    """Inducing queries = q-projection of the normed CLS tokens, tiled to n, plus noise."""
    blk = agg.blocks[i]
    attn = blk.attention
    with torch.no_grad():
        q = attn.q_projection(blk.layernorm(agg.cls_tokens)).view(-1, attn.num_heads, attn.head_dim)
        q = q.repeat((n + len(q) - 1) // len(q), 1, 1)[:n]
        q = q + 0.1 * q.std() * torch.randn_like(q)
    return torch.nn.Parameter(q.float())


def set_hybrid(model, cfg=64, blocks=(0, 1), transfer: bool = False) -> None:
    """Switch `model` (a TabPFNV3) to a hybrid config (see module doc); None restores the
    original attention everywhere. An int is the v1 chunk size (with `blocks`).
    New weights are created fresh (load them afterwards, see load_student_into)."""
    agg = model.column_aggregator
    for blk in agg.blocks:
        blk.attention._hybrid = None
    for blk in model.feature_distribution_embedder.layers:
        blk._tsfm_s1 = False
    model.feature_distribution_embedder._tsfm_mlp_on = False
    for blk in model.icl_blocks:
        blk.icl_attention._tsfm_linear = False
        blk.icl_attention._tsfm_at_store = None
    model._tsfm_at = None
    if cfg is None:
        model._hybrid_cfg = None
        return
    if isinstance(cfg, int):
        cfg = {"chunk": cfg, "blocks": list(blocks)}
    cfg = {k: v for k, v in cfg.items() if k in ("chunk", "blocks", "s1", "s2", "s3")}
    if "chunk" in cfg:  # v1
        for i in cfg["blocks"]:
            assert i < len(agg.blocks) - 1, "the last block is the CLS readout (already cheap)"
            agg.blocks[i].attention._hybrid = ("local", agg.num_cls_tokens, cfg["chunk"])
        model._hybrid_cfg = cfg
        return
    s1, s2, s3 = cfg.get("s1"), cfg.get("s2"), cfg.get("s3")
    if s1 and s1["kind"] == "mlp":
        fde = model.feature_distribution_embedder
        if not hasattr(fde, "tsfm_mlp"):
            iv = fde.layers[0].inducing_vectors
            E = iv.shape[1]
            fde.tsfm_mlp = MLPStage1(E, s1.get("depth", 1), s1.get("hidden", 2 * E),
                                     s1.get("summary", "A"), model.x_embed.in_features,
                                     s1.get("attn", 0)).to(iv.device)
        if s1.get("meta") and not hasattr(fde.tsfm_mlp, "meta"):
            fde.tsfm_mlp.meta = MetaEmbed(fde.layers[0].inducing_vectors.shape[1]).to(
                fde.layers[0].inducing_vectors.device)
        fde._tsfm_mlp_on = True
    elif s1:
        assert s1["kind"] == "inducing"
        for blk in model.feature_distribution_embedder.layers:
            if not hasattr(blk, "tsfm_ind1"):
                m = blk.inducing_vectors.shape[0]
                assert s1["n"] in (m, m // 2), "Stage 1: n must be the teacher's count or half of it"
                v = blk.inducing_vectors.detach() if s1["n"] == m else _merge_pairs(blk.inducing_vectors)
                blk.tsfm_ind1 = torch.nn.Parameter(v.float().clone())
            blk._tsfm_s1 = True
    if s2:
        assert s2["kind"] == "inducing"
        for i in s2["blocks"]:
            assert i < len(agg.blocks) - 1, "the last block is the CLS readout (already cheap)"
            attn = agg.blocks[i].attention
            if not hasattr(attn, "tsfm_inducing"):
                attn.tsfm_inducing = _init_inducing(agg, i, s2["n"])
            attn._hybrid = ("inducing", agg.num_cls_tokens)
    if s3:
        assert s3["kind"] == "linear"
        model._tsfm_at = [] if transfer else None
        for i, blk in enumerate(model.icl_blocks):
            if i in s3["full_layers"]:
                continue
            a = blk.icl_attention
            dev = a.q_projection.weight.device
            if not hasattr(a, "tsfm_phi_q"):
                eye = torch.eye(a.head_dim, s3["feat"], device=dev).expand(a.num_heads, -1, -1)
                a.tsfm_phi_q = torch.nn.Parameter(eye.clone())
                a.tsfm_phi_k = torch.nn.Parameter(eye.clone())
            a._tsfm_linear = True
            if transfer:
                for nm in ("q", "k", "v"):
                    a.register_buffer(f"tsfm_ref_{nm}", getattr(a, f"{nm}_projection").weight.detach().clone(),
                                      persistent=False)
                a.register_buffer("tsfm_ref_o", a.out_projection.weight.detach().clone(), persistent=False)
                a._tsfm_at_store = model._tsfm_at
    model._hybrid_cfg = cfg


def pop_transfer(model) -> torch.Tensor | None:
    """Mean attention-transfer MSE of the forward passes since the last call (None if off)."""
    store = getattr(model, "_tsfm_at", None)
    if not store:
        return None
    out = torch.stack(store).mean()
    store.clear()
    return out


# ---------------------------------------------------------------- checkpoints

def save_student(model, path: str | Path, base_ckpt: str | Path = DEFAULT_BASE_CKPT,
                 extra: dict | None = None) -> None:
    """Teacher checkpoint with the student's weights (same keys) + new weights + hybrid config."""
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    crit = {k: v for k, v in ck["state_dict"].items() if "criterion." in k}  # kept as is
    teacher_keys = set(ck["state_dict"]) - set(crit)
    missing = teacher_keys - set(sd)
    assert not missing, f"student lacks teacher keys: {sorted(missing)[:5]}"
    ck["state_dict"] = {**{k: sd[k] for k in teacher_keys}, **crit}
    ck["tsfm_extra"] = {k: v for k, v in sd.items() if k not in teacher_keys}
    ck["tsfm_hybrid"] = dict(model._hybrid_cfg or {}, **(extra or {}))
    torch.save(ck, path)


def student_cfg(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)["tsfm_hybrid"]


def apply_student(model, cfg: dict, extra: dict | None = None) -> None:
    """Make a model loaded from a student checkpoint hybrid and load its new weights."""
    set_hybrid(model, cfg)
    if extra:
        res = model.load_state_dict(extra, strict=False)
        assert not res.unexpected_keys, f"unknown student weights: {res.unexpected_keys[:5]}"


def load_student_into(clf, cfg: dict, extra: dict | None = None, key=None) -> None:
    """After clf.fit (clf built with model_path=student ckpt): make its models hybrid. With
    `key`, a model already switched for that key (TabPFN's cached instance) is left as is."""
    for m in clf.models_:
        if STUDENT_CACHE and key is not None and getattr(m, "_tsfm_student_key", None) == key:
            continue
        apply_student(m, cfg, extra)
        m._tsfm_student_key = key


# ---------------------------------------------------------------- column metadata (v4 Phase 2)

def interval_meta(q, L: int, rng: np.random.Generator, n_extra: int = 0) -> np.ndarray:
    """Raw column metadata of interval features q = (channel, start, end, stat) on series of
    length L, + n_extra unknown columns (e.g. static ones appended after them): (C, 4) float32
    [stat id, start / L, length / L, channel tag]. Tags are random distinct ids in 0..N_CHAN-1
    per channel (rng), so the model sees "same channel", not which one."""
    chan, start, end, stat = (np.asarray(a) for a in q)
    n_ch = int(chan.max()) + 1
    tags = rng.permutation(max(N_CHAN, n_ch))[:n_ch] % N_CHAN
    m = np.stack([stat, start / L, (end - start) / L, tags[chan]], 1).astype(np.float32)
    return np.concatenate([m, np.full((n_extra, 4), -1, np.float32)])


@torch.no_grad()
def column_sources(clf, X_ref: np.ndarray) -> list[torch.Tensor]:
    """For a fitted TabPFNClassifier: per model forward of predict_proba (ensemble member, in
    call order) the raw column of each model-input column (-1 = derived from several, e.g. SVD
    or fingerprint). Probe: predict on C+1 rows (a base row, then one row per raw column with
    that column changed) with the forward replaced by a stub that records the model input; a
    model column follows the probe row(s) that change it (TabPFN's per-row transforms)."""
    import warnings
    X = np.asarray(X_ref, np.float64)
    C = X.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        lo, hi, mx = np.nanquantile(X, 0.25, 0), np.nanquantile(X, 0.75, 0), np.nanmax(X, 0)
    hi = np.where(hi != lo, hi, np.where(mx != lo, mx, lo + 1))
    lo, hi = np.nan_to_num(lo), np.nan_to_num(hi, nan=1.0)
    P = np.repeat(lo[None], C + 1, 0)
    P[np.arange(1, C + 1), np.arange(C)] = hi[np.arange(C)]
    seen: list[torch.Tensor] = []
    k_out = next(m.max_num_classes for m in clf.models_[0].modules() if hasattr(m, "max_num_classes"))

    def stub(x, y, *a, **kw):
        x = x["main"] if isinstance(x, dict) else x
        seen.append(x[-(C + 1):, 0].float().cpu())
        return x.new_zeros(x.shape[0] - y.shape[0], x.shape[1], k_out)
    for m in clf.models_:
        m.forward = stub  # instance attribute: nn.Module.__call__ uses it
    try:
        clf.predict_proba(P.astype(np.float32))
    finally:
        for m in clf.models_:
            del m.forward
    out = []
    for t in seen:
        d = (t[1:] - t[:1]).abs() > 1e-5 * (1 + t[:1].abs())  # (C raw, C model)
        out.append(torch.where(d.sum(0) == 1, d.float().argmax(0), -1))
    return out


def model_meta(raw_meta: np.ndarray, src: torch.Tensor) -> torch.Tensor:
    """Raw column metadata (C, 4) + column_sources map -> (1, C_model, 4) for model.tsfm_meta."""
    m = torch.as_tensor(raw_meta, dtype=torch.float32)
    out = torch.full((len(src), 4), -1.0)
    ok = src >= 0
    out[ok] = m[src[ok]]
    return out[None]


_STUDENT_CK: dict = {}  # (path, mtime) -> (hybrid config, new weights): read each checkpoint once
STUDENT_CACHE = True  # False: reload + re-switch on every fit (the old behaviour, for timing)


def _student_ck(path: Path):
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _STUDENT_CK or not STUDENT_CACHE:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        _STUDENT_CK[key] = (ck.get("tsfm_hybrid"), ck.get("tsfm_extra"))
    return key, _STUDENT_CK[key]


def student_classifier():
    """TabPFNClassifier subclass: with model_path = a student checkpoint, fit() switches the
    loaded model(s) to the stored hybrid config. Any other model_path behaves as usual."""
    from tabpfn import TabPFNClassifier

    class StudentClassifier(TabPFNClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self._tsfm_meta = None
            path = Path(str(self.model_path))
            if path.suffix == ".ckpt" and path.exists():
                key, (cfg, extra) = _student_ck(path)
                if cfg:
                    load_student_into(self, cfg, extra, key)
            return self

        def uses_meta(self) -> bool:
            return any(hasattr(getattr(m.feature_distribution_embedder, "tsfm_mlp", None), "meta")
                       for m in self.models_)

        def set_meta(self, X_train, raw_meta: np.ndarray) -> None:
            """Column metadata (interval_meta) for the following predict calls: mapped per
            ensemble member through the fitted preprocessing (column_sources)."""
            self._tsfm_meta = [model_meta(raw_meta, s) for s in column_sources(self, X_train)]

        def predict_proba(self, X):
            if not getattr(self, "_tsfm_meta", None):
                return super().predict_proba(X)
            calls = iter(self._tsfm_meta)

            def pre(m, args, kwargs):  # one forward per ensemble member, in the probed order
                m.tsfm_meta = next(calls)
            hs = [m.register_forward_pre_hook(pre, with_kwargs=True) for m in self.models_]
            try:
                return super().predict_proba(X)
            finally:
                for h in hs:
                    h.remove()
                for m in self.models_:
                    m.tsfm_meta = None
    return StudentClassifier
