"""Tasks where position, magnitude, spectrum, or global statistics matter."""
import math
import torch
from tsfm.data.common import Meta, Rng

KINDS = ("position", "amplitude", "frequency", "phase", "interval", "mean", "variance", "slope")


def generate(meta: Meta, labels: torch.Tensor, rng: Rng):
    r, length, k = meta.rows, meta.length, meta.n_classes
    kind = rng.choice(list(KINDS))
    t = torch.linspace(-1, 1, length, device=rng.device)
    levels = torch.linspace(-1, 1, k, device=rng.device)[rng.perm(k)]
    level = levels[labels, None]
    noise = meta.noise * rng.uniform(0.05, 0.5) if meta.hard else rng.uniform(0.01, 0.08)
    x = noise * rng.randn(r, length)
    freq = rng.uniform(1, max(1.1, min(8, length / 8)))
    phase = rng.uniform(-math.pi, math.pi)
    wave = torch.sin(math.pi * freq * (t + 1) + phase)
    separation = meta.sep * rng.loguniform(0.02, 0.2) if meta.hard else rng.loguniform(0.08, 0.5)
    if kind == "position":
        # Identical motif; only its exact location identifies the class.
        positions = torch.linspace(1, length - 2, k, device=rng.device).round().long()
        positions = positions[rng.perm(k)][labels]
        if meta.hard:  # jittered, wider bump instead of an exact single-point spike
            positions = positions + rng.randint_t(-2, 2, (r,))
            tt = torch.arange(length, device=rng.device)
            width = rng.uniform(1.0, max(1.5, length / (4 * k)))
            x += rng.uniform(0.3, 1.0) * torch.exp(-0.5 * ((tt - positions[:, None]) / width) ** 2)
        else:
            x[torch.arange(r, device=rng.device), positions] += rng.uniform(0.5, 1.5)
    elif kind == "amplitude":
        x += (1 + separation * level) * wave
    elif kind == "frequency":
        x += torch.sin(math.pi * (freq + separation * level) * (t + 1) + phase)
    elif kind == "phase":
        x += torch.sin(math.pi * freq * (t + 1) + phase + separation * level)
    elif kind == "interval":
        start = rng.randint(0, length - 3)
        end = rng.randint(start + 2, length)
        statistic = rng.choice(["mean", "variance", "slope"])
        x += 0.1 * rng.randn(r, length)
        if statistic == "mean":
            x[:, start:end] += separation * level
        elif statistic == "variance":
            x[:, start:end] *= torch.exp((4 * separation if meta.hard else 2) * level)
        else:
            x[:, start:end] += level * torch.linspace(-1, 1, end - start, device=rng.device)
    elif kind == "mean":
        x += 0.2 * wave + separation * level
    elif kind == "variance":
        x = (0.3 * torch.exp((4 * separation if meta.hard else 1) * level)) * rng.randn(r, length)
    else:
        x += 0.2 * wave + separation * level * t
    return x, kind
