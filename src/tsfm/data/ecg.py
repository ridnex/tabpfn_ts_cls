"""ECG-like: quasi-periodic beats; class = beat shape.

A beat is a sum of Gaussian waves (P, Q, R, S, T-like). Each class changes
1-2 wave parameters a little. Per-series nuisance: heart rate, rate
variability, start phase, baseline wander, amplitude, noise.
"""
from __future__ import annotations

import math

import torch

from tsfm.data.common import Meta, Rng

# (centre within beat, width, amplitude) for P, Q, R, S, T
BASE_WAVES = [(0.20, 0.04, 0.15), (0.36, 0.012, -0.15), (0.40, 0.012, 1.0),
              (0.44, 0.012, -0.25), (0.70, 0.06, 0.3)]


def generate(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    R, L, K = meta.rows, meta.length, meta.n_classes
    dev = rng.device
    waves = torch.tensor(BASE_WAVES, device=dev)  # (5, 3)
    waves = waves * torch.exp(0.2 * rng.randn(5, 3))  # a new "patient type" per dataset
    sep = meta.sep * rng.loguniform(0.05, 0.6)
    waves_k = waves.expand(K, 5, 3).clone()
    for k in range(K):
        for j in rng.perm(5)[: rng.randint(1, 2)].tolist():
            p = rng.randint(0, 2)  # centre, width or amplitude
            waves_k[k, j, p] *= math.exp(sep * rng.randn().item())

    # Beat period in samples: 2-8 beats per series, per-series rate.
    beats = rng.uniform(2, 8)
    period = (L / beats) * torch.exp(0.1 * rng.randn(R, 1))
    t = torch.arange(L, device=dev)[None].float()
    # Phase with mild beat-to-beat variability, random start.
    hrv = 0.03 * torch.cumsum(rng.randn(R, L), 1) / math.sqrt(L)
    phase = (t / period + rng.rand(R, 1) + hrv) % 1.0  # position inside the current beat

    W = waves_k[labels]  # (R, 5, 3)
    d = phase[:, None, :] - W[:, :, 0:1]
    x = (W[:, :, 2:3] * torch.exp(-0.5 * (d / W[:, :, 1:2]) ** 2)).sum(1)

    wander = rng.uniform(0, 0.3) * torch.sin(
        2 * math.pi * rng.uniform(0.2, 1.5) * t / L + 2 * math.pi * rng.rand(R, 1))
    amp = torch.exp(0.15 * rng.randn(R, 1))
    return amp * x + wander + meta.noise * rng.loguniform(0.005, 0.08) * rng.randn(R, L)
