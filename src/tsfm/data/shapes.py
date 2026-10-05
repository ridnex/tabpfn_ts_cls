"""Generator 1 - shapes: each class has its own motif(s), placed in each series.

Series = background + class motifs (+ optional shared distractor) + noise.
Motifs are usually at a random position per series (shift-invariant task);
sometimes at a class-specific position with jitter (position matters).
"""
from __future__ import annotations

import math

import torch

from tsfm.data.common import Meta, Rng

MOTIF_KINDS = ["bump", "triangle", "square", "sine_burst", "ramp", "smooth", "spike"]


def random_motif(w: int, rng: Rng) -> torch.Tensor:
    u = torch.linspace(0, 1, w, device=rng.device)
    hann = torch.sin(math.pi * u) ** 2
    kind = rng.choice(MOTIF_KINDS)
    if kind == "bump":
        m = torch.exp(-0.5 * ((u - 0.5) / rng.uniform(0.08, 0.25)) ** 2)
    elif kind == "triangle":
        m = 1 - (2 * u - 1).abs()
    elif kind == "square":
        m = torch.ones_like(u)
    elif kind == "sine_burst":
        m = torch.sin(2 * math.pi * rng.uniform(1, 4) * u) * hann
    elif kind == "ramp":
        m = u if rng.bernoulli(0.5) else 1 - u
    elif kind == "smooth":
        walk = torch.cumsum(rng.randn(w), 0)
        walk = walk - (walk[0] + (walk[-1] - walk[0]) * u)  # detrend
        m = walk * hann
    else:  # spike
        m = torch.exp(-(u - 0.5).abs() / rng.uniform(0.01, 0.05))
    return m / m.abs().max().clamp_min(1e-6)


def background(rows: int, length: int, rng: Rng) -> torch.Tensor:
    x = torch.zeros(rows, length, device=rng.device)
    kind = rng.choice(["none", "walk", "sine"], [0.4, 0.3, 0.3])
    if kind == "walk":
        walk = torch.cumsum(rng.randn(rows, length), 1)
        x = x + rng.uniform(0.2, 1.0) * walk / walk.std(1, keepdim=True).clamp_min(1e-6)
    elif kind == "sine":
        t = torch.arange(length, device=rng.device) / length
        freq = rng.loguniform(0.5, 5) * (1 + 0.2 * rng.randn(rows, 1))
        phase = 2 * math.pi * rng.rand(rows, 1)
        x = x + rng.uniform(0.2, 1.0) * torch.sin(2 * math.pi * freq * t + phase)
    return x


def _add_motif(x, rows_idx, motif, amp, pos):
    """x[rows_idx[i], pos[i]:pos[i]+w] += amp[i] * motif (in place)."""
    w = len(motif)
    cols = pos[:, None] + torch.arange(w, device=x.device)[None, :]
    r = rows_idx[:, None].expand_as(cols)
    x.index_put_((r, cols), amp[:, None] * motif[None, :], accumulate=True)


def generate(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    if meta.hard:
        return generate_hard(meta, labels, rng)
    R, L, K = meta.rows, meta.length, meta.n_classes
    x = background(R, L, rng)
    n_motifs = rng.randint(1, 3)
    fixed_pos = rng.bernoulli(0.2)
    rows_all = torch.arange(R, device=rng.device)

    for k in range(K):
        rows_k = rows_all[labels == k]
        n = len(rows_k)
        if n == 0:
            continue
        for _ in range(n_motifs):
            w = max(3, min(L, int(L * rng.uniform(0.05, 0.4))))
            motif = random_motif(w, rng)
            amp = rng.uniform(0.5, 2.0) * (1 if rng.bernoulli(0.5) else -1)
            amps = amp * (1 + 0.2 * rng.randn(n))
            if fixed_pos:
                center = rng.randint(0, L - w)
                jitter = max(1, int(0.05 * L))
                pos = (center + rng.randint_t(-jitter, jitter, (n,))).clamp(0, L - w)
            else:
                pos = rng.randint_t(0, L - w, (n,))
            _add_motif(x, rows_k, motif, amps, pos)

    if rng.bernoulli(0.5):  # same distractor for every class
        w = max(3, min(L, int(L * rng.uniform(0.05, 0.3))))
        motif = random_motif(w, rng)
        amps = rng.uniform(0.5, 2.0) * (1 + 0.2 * rng.randn(R))
        _add_motif(x, rows_all, motif, amps, rng.randint_t(0, L - w, (R,)))

    return x + rng.uniform(0.05, 0.5) * rng.randn(R, L)


def _place(x, rows, motif, amp, L, rng, fixed_pos):
    """Add one motif to each row in `rows`, random or class-fixed position."""
    n, w = len(rows), len(motif)
    amps = amp * (1 + 0.25 * rng.randn(n))
    if fixed_pos:
        jitter = max(1, int(0.08 * L))
        pos = (rng.randint(0, L - w) + rng.randint_t(-jitter, jitter, (n,))).clamp(0, L - w)
    else:
        pos = rng.randint_t(0, L - w, (n,))
    _add_motif(x, rows, motif, amps, pos)


def generate_hard(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    """Classes that are close: shared motifs, small variations, weak signal.

    own     - each class has its own motif(s), but weaker vs noise
    shared  - one motif pool; a class is a combination of pool motifs
    variant - one motif type for all; classes differ by a small stretch/skew
    """
    R, L, K = meta.rows, meta.length, meta.n_classes
    x = background(R, L, rng)
    rows_all = torch.arange(R, device=rng.device)
    fixed_pos = rng.bernoulli(0.2)
    mode = rng.choice(["own", "shared", "variant"])

    def width():
        return max(3, min(L, int(L * rng.uniform(0.05, 0.3))))

    if mode == "own":
        for k in range(K):
            rows_k = rows_all[labels == k]
            if len(rows_k):
                amp = meta.sep * rng.uniform(0.3, 1.2) * (1 if rng.bernoulli(0.5) else -1)
                _place(x, rows_k, random_motif(width(), rng), amp, L, rng, fixed_pos)
    elif mode == "shared":
        # Enough pool motifs that every class gets a distinct non-empty subset.
        n_pool = max(rng.randint(2, 4), math.ceil(math.log2(K + 1)))
        pool = [(random_motif(width(), rng), meta.sep * rng.uniform(0.3, 1.2)) for _ in range(n_pool)]
        order = (rng.perm(2 ** n_pool - 1) + 1).tolist()
        for k in range(K):
            rows_k = rows_all[labels == k]
            mask = order[k]
            for j, (motif, amp) in enumerate(pool):
                if len(rows_k) and mask >> j & 1:
                    _place(x, rows_k, motif, amp, L, rng, fixed_pos)
    else:  # variant
        w0 = width()
        base = random_motif(w0, rng)
        amp = rng.uniform(0.4, 1.2)
        sep = min(0.9, meta.sep * rng.loguniform(0.1, 0.5))
        stretch = torch.linspace(1 - sep, 1 + sep, K, device=rng.device)[rng.perm(K)]
        for k in range(K):
            rows_k = rows_all[labels == k]
            w = max(3, min(L, int(round(w0 * stretch[k].item()))))
            motif = torch.nn.functional.interpolate(
                base[None, None], size=w, mode="linear", align_corners=True)[0, 0]
            if len(rows_k):
                _place(x, rows_k, motif, amp, L, rng, fixed_pos)

    for _ in range(rng.randint(0, 2)):  # distractors shared by all classes
        w = width()
        _place(x, rows_all, random_motif(w, rng), rng.uniform(0.3, 1.2), L, rng, False)
    return x + meta.noise * rng.uniform(0.1, 0.6) * rng.randn(R, L)
