"""Spectro-like: smooth baseline + peaks; classes differ by small peak changes.

Mimics UCR spectrograph sets (Beef, OliveOil, Coffee, EthanolLevel): all
series share one base spectrum; each class slightly changes the height,
position or width of a few peaks. Per-series nuisance: overall scale,
baseline drift, small peak jitter, noise.
"""
from __future__ import annotations

import math

import torch

from tsfm.data.common import Meta, Rng


def _smooth_baseline(R: int, L: int, rng: Rng) -> torch.Tensor:
    t = torch.linspace(0, 1, L, device=rng.device)
    x = torch.zeros(R, L, device=rng.device)
    for h in range(1, 4):  # a few low-frequency cosines, shared shape + per-series wobble
        a = rng.uniform(-0.3, 0.3) / h + 0.05 * rng.randn(R, 1)
        x = x + a * torch.cos(math.pi * h * t + rng.uniform(0, math.pi))
    return x


def generate(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    R, L, K = meta.rows, meta.length, meta.n_classes
    t = torch.linspace(0, 1, L, device=rng.device)
    n_peaks = rng.randint(2, 8)
    pos = torch.stack([torch.tensor(rng.uniform(0.05, 0.95)) for _ in range(n_peaks)]).to(rng.device)
    wid = torch.stack([torch.tensor(rng.loguniform(0.005, 0.08)) for _ in range(n_peaks)]).to(rng.device)
    hgt = torch.stack([torch.tensor(rng.uniform(0.2, 1.5)) for _ in range(n_peaks)]).to(rng.device)

    # Class effect: a few peaks change a little, in height, position or width.
    sep = meta.sep * rng.loguniform(0.02, 0.3)
    pos_k, wid_k, hgt_k = (v.expand(K, n_peaks).clone() for v in (pos, wid, hgt))
    for k in range(K):
        for j in rng.perm(n_peaks)[: rng.randint(1, min(3, n_peaks))].tolist():
            kind = rng.choice(["height", "shift", "width"])
            z = rng.randn().item()
            if kind == "height":
                hgt_k[k, j] *= math.exp(sep * z)
            elif kind == "shift":
                pos_k[k, j] += sep * wid[j] * 2 * z
            else:
                wid_k[k, j] *= math.exp(sep * z)

    jitter = rng.uniform(0.0, 0.05)
    P = pos_k[labels] + jitter * 0.2 * wid[None] * rng.randn(R, n_peaks)
    W = wid_k[labels] * torch.exp(jitter * rng.randn(R, n_peaks))
    H = hgt_k[labels] * torch.exp(jitter * rng.randn(R, n_peaks))
    peaks = (H[:, :, None] * torch.exp(-0.5 * ((t[None, None] - P[:, :, None]) / W[:, :, None]) ** 2)).sum(1)

    scale = torch.exp(rng.uniform(0.0, 0.2) * rng.randn(R, 1))
    x = scale * (peaks + _smooth_baseline(R, L, rng))
    return x + meta.noise * rng.loguniform(0.002, 0.05) * rng.randn(R, L)
