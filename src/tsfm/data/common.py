"""Shared pieces for the synthetic TS classification prior."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class DataConfig:
    min_rows: int = 16
    max_rows: int = 2000
    min_len: int = 16
    max_len: int = 1024
    min_classes: int = 2
    max_classes: int = 10
    train_frac: tuple[float, float] = (0.3, 0.8)
    max_cells: int = 300_000  # rows * length cap, keeps one step on one A100
    imbalance_prob: float = 0.2  # share of datasets with unbalanced classes
    generators: dict[str, float] = field(
        default_factory=lambda: {"shapes": 1.0, "signals": 1.0, "labeler": 1.0}
    )
    # Stage 0 experiment. hard=False keeps the earlier prior exactly.
    hard: bool = False  # harder class separation in shapes/signals/sensitive
    width: int = 0  # model input columns per row; 0 = series length (raw input)
    max_series_cells: int = 2_000_000  # rows * length cap (Stage 0 conv memory)
    warp_prob: float = 0.0  # smooth random time-warp per series
    background_prob: float = 0.0  # add a random unlabeled series on top
    znorm_prob: float = 0.0  # per-series z-normalisation (UCR convention)
    # Run Y: scale class separation / noise in the hard generators (1.0 = Stage 0 data).
    sep_mult: float = 1.0
    noise_mult: float = 1.0


@dataclass
class Task:
    """One synthetic dataset, already split. Tensors live on the sampler device."""

    x_train: torch.Tensor  # (N, L) float32
    y_train: torch.Tensor  # (N,) long
    x_test: torch.Tensor  # (M, L)
    y_test: torch.Tensor  # (M,)
    n_classes: int
    generator: str


class Rng:
    """Thin wrapper over a torch.Generator so every draw is reproducible."""

    def __init__(self, seed: int, device: torch.device):
        self.device = device
        self.g = torch.Generator(device=device)
        self.g.manual_seed(seed)

    def rand(self, *shape) -> torch.Tensor:
        return torch.rand(shape, generator=self.g, device=self.device)

    def randn(self, *shape) -> torch.Tensor:
        return torch.randn(shape, generator=self.g, device=self.device)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.rand().item()

    def loguniform(self, lo: float, hi: float) -> float:
        return math.exp(self.uniform(math.log(lo), math.log(hi)))

    def randint(self, lo: int, hi: int) -> int:
        """Inclusive on both ends."""
        return int(torch.randint(lo, hi + 1, (), generator=self.g, device=self.device).item())

    def randint_t(self, lo: int, hi: int, shape) -> torch.Tensor:
        """Tensor of ints in [lo, hi] inclusive."""
        return torch.randint(lo, hi + 1, shape, generator=self.g, device=self.device)

    def choice(self, options: list, weights: list[float] | None = None):
        w = torch.tensor(weights if weights else [1.0] * len(options),
                         device=self.device, dtype=torch.float32)
        return options[int(torch.multinomial(w, 1, generator=self.g).item())]

    def bernoulli(self, p: float) -> bool:
        return self.rand().item() < p

    def perm(self, n: int) -> torch.Tensor:
        return torch.randperm(n, generator=self.g, device=self.device)


@dataclass
class Meta:
    rows: int
    length: int
    n_classes: int
    class_probs: torch.Tensor  # (K,)
    hard: bool = False
    sep: float = 1.0  # class-separation multiplier (hard mode)
    noise: float = 1.0  # noise multiplier (hard mode)


def sample_meta(cfg: DataConfig, rng: Rng) -> Meta:
    length = int(round(rng.loguniform(cfg.min_len, cfg.max_len)))
    # Log-uniform rows -> more small datasets, like UCR (median ~150 train rows).
    rows = int(round(rng.loguniform(cfg.min_rows, cfg.max_rows)))
    width = cfg.width or length
    rows = min(rows, cfg.max_cells // width, cfg.max_series_cells // length)
    rows = max(cfg.min_rows, rows)
    # Half the time 2-4 classes (UCR median is 3), otherwise the full range.
    hi = min(4, cfg.max_classes) if rng.bernoulli(0.5) else cfg.max_classes
    k = rng.randint(cfg.min_classes, hi)
    k = min(k, rows // 4)  # enough rows per class
    k = max(k, 2)
    if rng.bernoulli(cfg.imbalance_prob):
        alpha = torch.ones(k, device=rng.device)
        p = torch._sample_dirichlet(alpha, generator=rng.g)
        p = 0.9 * p + 0.1 / k  # no class vanishes
    else:
        p = torch.full((k,), 1.0 / k, device=rng.device)
    return Meta(rows, length, k, p, cfg.hard, cfg.sep_mult, cfg.noise_mult)


def sample_labels(meta: Meta, rng: Rng) -> torch.Tensor:
    return torch.multinomial(meta.class_probs, meta.rows, replacement=True, generator=rng.g)


def finalize(x: torch.Tensor, y: torch.Tensor, cfg: DataConfig, rng: Rng, name: str) -> Task | None:
    """Relabel, shuffle, split so every class is in train. None if unusable."""
    if not torch.isfinite(x).all():
        return None
    present = torch.unique(y)
    k = len(present)
    if k < 2:
        return None
    # Consecutive labels in random order, so class 0 is not always the same kind.
    remap = torch.full((int(y.max()) + 1,), -1, dtype=torch.long, device=y.device)
    remap[present] = rng.perm(k)
    y = remap[y]

    n = len(y)
    order = rng.perm(n)
    y_ord = y[order]
    # First occurrence of each class goes to train.
    first = torch.zeros(n, dtype=torch.bool, device=y.device)
    for c in range(k):
        first[(y_ord == c).nonzero()[0, 0]] = True
    forced, rest = order[first], order[~first]
    n_train = int(round(rng.uniform(*cfg.train_frac) * n))
    n_train = min(max(n_train, k + 1), n - 1)
    n_extra = n_train - len(forced)
    tr = torch.cat([forced, rest[:n_extra]])
    te = rest[n_extra:]
    if len(te) == 0:
        return None
    return Task(x[tr], y[tr], x[te], y[te], k, name)
