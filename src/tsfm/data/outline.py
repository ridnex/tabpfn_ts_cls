"""Outline-like: radial profile of a closed 2-D shape; class = shape.

Mimics UCR image-outline sets (e.g. leaves, fish, phalanges): the series is
the distance from the centre to the contour, read around the shape. Random
rotation = circular shift of the series, so the class must be read from the
shape, not the position. Per-series nuisance: size, small shape jitter, noise.
"""
from __future__ import annotations

import math

import torch

from tsfm.data.common import Meta, Rng


def generate(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    R, L, K = meta.rows, meta.length, meta.n_classes
    dev = rng.device
    H = rng.randint(3, 10)  # harmonics
    h = torch.arange(1, H + 1, device=dev).float()
    decay = h ** -rng.uniform(1.0, 2.0)
    a_base = rng.randn(H) * decay
    b_base = rng.randn(H) * decay
    sep = meta.sep * rng.loguniform(0.05, 0.5)
    a_k = a_base + sep * rng.randn(K, H) * decay
    b_k = b_base + sep * rng.randn(K, H) * decay

    jit = meta.noise * rng.uniform(0.02, 0.15)
    a = a_k[labels] + jit * rng.randn(R, H) * decay
    b = b_k[labels] + jit * rng.randn(R, H) * decay
    theta = torch.linspace(0, 2 * math.pi, L + 1, device=dev)[:-1]
    arg = h[None, :, None] * theta[None, None, :]
    r = 1 + 0.3 * (a[:, :, None] * torch.cos(arg) + b[:, :, None] * torch.sin(arg)).sum(1)

    if rng.bernoulli(0.7):  # random rotation -> circular shift per series
        shift = rng.randint_t(0, L - 1, (R,))
        idx = (torch.arange(L, device=dev)[None] + shift[:, None]) % L
        r = torch.gather(r, 1, idx)
    size = torch.exp(0.1 * rng.randn(R, 1))
    return size * r + rng.loguniform(0.002, 0.05) * rng.randn(R, L)
