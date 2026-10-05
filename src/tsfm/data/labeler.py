"""Generator 3 - random labeler: random series -> random 1D CNN -> class.

Series come from a random mix of components with per-series parameters (no
class structure). A random conv net with global pooling scores each series;
scores are cut into classes. Labels therefore depend on local temporal
patterns, pooled over time, with a huge variety of decision rules.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from tsfm.data.common import Meta, Rng


def _smooth_noise(R, L, rng):
    cutoff = torch.exp(torch.empty(R, 1, device=rng.device).uniform_(
        math.log(2), math.log(max(3, L / 2)), generator=rng.g))
    freqs = torch.arange(L // 2 + 1, device=rng.device)[None, :]
    spec = torch.fft.rfft(rng.randn(R, L)) * torch.exp(-0.5 * (freqs / cutoff) ** 2)
    return torch.fft.irfft(spec, L)


def _sines(R, L, rng):
    t = torch.arange(L, device=rng.device) / L
    x = torch.zeros(R, L, device=rng.device)
    for _ in range(rng.randint(1, 3)):
        f = torch.exp(torch.empty(R, 1, device=rng.device).uniform_(
            math.log(0.5), math.log(max(1, L / 6)), generator=rng.g))
        x = x + rng.rand(R, 1) * torch.sin(2 * math.pi * f * t + 2 * math.pi * rng.rand(R, 1))
    return x


def _walk(R, L, rng):
    return torch.cumsum(rng.randn(R, L), 1)


def _spikes(R, L, rng):
    impulses = (rng.rand(R, L) < rng.loguniform(0.002, 0.05)).float() * rng.randn(R, L)
    w = max(3, int(L * rng.uniform(0.01, 0.1))) | 1
    kern = torch.exp(-0.5 * torch.linspace(-2, 2, w, device=rng.device) ** 2)
    return F.conv1d(impulses[:, None], kern[None, None], padding=w // 2)[:, 0, :L]


COMPONENTS = {"smooth": _smooth_noise, "sines": _sines, "walk": _walk, "spikes": _spikes}


def random_series(R: int, L: int, rng: Rng) -> torch.Tensor:
    names = list(COMPONENTS)
    n = rng.randint(1, 3)
    chosen = [names[i] for i in rng.perm(len(names))[:n].tolist()]
    x = torch.zeros(R, L, device=rng.device)
    for name in chosen:
        c = COMPONENTS[name](R, L, rng)
        c = c / c.std(1, keepdim=True).clamp_min(1e-6)
        x = x + rng.uniform(0.3, 1.0) * (0.5 + rng.rand(R, 1)) * c
    return x


ACTS = {"relu": F.relu, "tanh": torch.tanh, "abs": torch.abs, "sin": torch.sin}


@torch.no_grad()
def random_cnn_features(x: torch.Tensor, rng: Rng) -> torch.Tensor:
    """(R, L) -> (R, ch) pooled features of a random conv net."""
    h = x[:, None, :]
    for _ in range(rng.randint(1, 3)):
        c_in, c_out = h.shape[1], rng.randint(4, 16)
        k = rng.choice([3, 5, 7, 9, 11, 15])
        dil = rng.choice([1, 2, 4])
        W = rng.randn(c_out, c_in, k) / math.sqrt(c_in * k)
        b = 0.5 * rng.randn(c_out)
        h = F.conv1d(h, W, b, padding="same", dilation=dil)
        h = ACTS[rng.choice(list(ACTS))](h)
    pool = rng.choice(["max", "mean", "std"])
    if pool == "max":
        return h.amax(-1)
    if pool == "mean":
        return h.mean(-1)
    return h.std(-1)


def generate_with_labels(meta: Meta, rng: Rng) -> tuple[torch.Tensor, torch.Tensor]:
    R, L, K = meta.rows, meta.length, meta.n_classes
    x = random_series(R, L, rng)
    feats = random_cnn_features(x, rng)
    feats = (feats - feats.mean(0)) / feats.std(0).clamp_min(1e-6)
    if rng.bernoulli(0.7):
        # Quantile cut of a 1-D score: class sizes follow meta.class_probs.
        score = feats @ rng.randn(feats.shape[1])
        cum = torch.cumsum(meta.class_probs, 0)[:-1]
        edges = torch.quantile(score, cum)
        y = torch.bucketize(score, edges)
    else:
        # Argmax of K random projections: classes need not be ordinal.
        y = (feats @ rng.randn(feats.shape[1], K)).argmax(1)
    x = x + (meta.noise if meta.hard else 1.0) * rng.uniform(0.02, 0.3) * rng.randn(R, L)
    return x, y
