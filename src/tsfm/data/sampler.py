"""Draws synthetic TS classification datasets on the fly (on GPU)."""
from __future__ import annotations

from collections.abc import Iterator

import torch

from tsfm.data import ecg, labeler, outline, sensitive, shapes, signals, spectro
from tsfm.data.common import DataConfig, Rng, Task, finalize, sample_labels, sample_meta

# Class-conditional families: generate(meta, labels, rng) -> x
CONDITIONAL = {"shapes": shapes.generate, "signals": signals.generate,
               "spectro": spectro.generate, "ecg": ecg.generate, "outline": outline.generate}
KNOWN = set(CONDITIONAL) | {"labeler", "sensitive"}


def time_warp(x: torch.Tensor, rng: Rng) -> torch.Tensor:
    """Smooth, monotone, per-series resampling of the time axis."""
    R, L = x.shape
    speed = labeler._smooth_noise(R, L, rng)
    speed = torch.exp(rng.uniform(0.1, 0.5) * speed / speed.std(1, keepdim=True).clamp_min(1e-6))
    pos = torch.cumsum(speed, 1)
    pos = (pos - pos[:, :1]) / (pos[:, -1:] - pos[:, :1]).clamp_min(1e-6) * (L - 1)
    lo = pos.floor().long().clamp(0, L - 1)
    hi = (lo + 1).clamp(max=L - 1)
    frac = pos - lo
    return torch.gather(x, 1, lo) * (1 - frac) + torch.gather(x, 1, hi) * frac


class TaskSampler:
    def __init__(self, cfg: DataConfig, device: torch.device | str, seed: int = 0):
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = Rng(seed, self.device)
        self.names = [n for n, w in cfg.generators.items() if w > 0]
        if not self.names or set(self.names) - KNOWN:
            raise ValueError("Unknown or empty generator mixture")
        self.weights = [cfg.generators[n] for n in self.names]

    def _nuisance(self, x: torch.Tensor, rng: Rng) -> torch.Tensor:
        cfg = self.cfg
        if cfg.warp_prob and rng.bernoulli(cfg.warp_prob):
            x = time_warp(x, rng)
        if cfg.background_prob and rng.bernoulli(cfg.background_prob):
            bg = labeler.random_series(*x.shape, rng)
            x = x + cfg.noise_mult * rng.uniform(0.1, 0.5) * x.std() * bg / bg.std().clamp_min(1e-6)
        if cfg.znorm_prob and rng.bernoulli(cfg.znorm_prob):
            x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
        return x

    def _draw(self, rng: Rng) -> Task | None:
        meta = sample_meta(self.cfg, rng)
        name = rng.choice(self.names, self.weights)
        if name == "labeler":
            x, y = labeler.generate_with_labels(meta, rng)
        elif name == "sensitive":
            y = sample_labels(meta, rng)
            x, kind = sensitive.generate(meta, y, rng)
            name = f"sensitive_{kind}"
        else:
            y = sample_labels(meta, rng)
            x = CONDITIONAL[name](meta, y, rng)
        return finalize(self._nuisance(x.float(), rng), y, self.cfg, rng, name)

    def sample(self, rng: Rng | None = None) -> Task:
        rng = rng or self.rng
        while True:
            task = self._draw(rng)
            if task is not None:
                return task

    def fixed_set(self, n: int, seed: int) -> Iterator[Task]:
        """Same n tasks every call (for validation). Regenerated, not stored."""
        rng = Rng(seed, self.device)
        for _ in range(n):
            yield self.sample(rng)
