"""Generator 2 - signals: each class has its own process parameters.

One family per dataset: sine mixture, AR(2), or Gaussian process. Class
parameters = shared base * exp(d * noise); small d gives hard, close classes.
Every series also gets its own small jitter, random phase and noise.
"""
from __future__ import annotations

import math

import torch

from tsfm.data.common import Meta, Rng


def _class_spread(base: torch.Tensor, d: float, rng: Rng) -> torch.Tensor:
    return base * torch.exp(d * rng.randn(*base.shape))


def sine(meta: Meta, labels: torch.Tensor, rng: Rng, d: float) -> torch.Tensor:
    R, L, K = meta.rows, meta.length, meta.n_classes
    nf = rng.randint(1, 3)
    f_base = torch.tensor([rng.loguniform(0.5, max(1.0, L / 8)) for _ in range(nf)],
                          device=rng.device)
    a_base = torch.tensor([rng.uniform(0.3, 1.5) for _ in range(nf)], device=rng.device)
    f_k = _class_spread(f_base.expand(K, nf), d, rng)  # (K, nf) cycles per series
    a_k = _class_spread(a_base.expand(K, nf), d, rng)
    f = f_k[labels] * (1 + 0.03 * rng.randn(R, nf))
    a = a_k[labels] * (1 + 0.1 * rng.randn(R, nf))
    phase = 2 * math.pi * rng.rand(R, nf)
    t = torch.arange(L, device=rng.device) / L
    arg = 2 * math.pi * f[:, :, None] * t[None, None, :] + phase[:, :, None]
    return (a[:, :, None] * torch.sin(arg)).sum(1)


def ar2(meta: Meta, labels: torch.Tensor, rng: Rng, d: float) -> torch.Tensor:
    """AR(2) with complex roots r*e^{+-i theta}, via FFT convolution of noise."""
    R, L, K = meta.rows, meta.length, meta.n_classes
    r_base = rng.uniform(0.5, 0.98)
    th_base = rng.loguniform(0.02, 2.5)
    logit = math.log(r_base / (1 - r_base))
    r_k = torch.sigmoid(logit + d * 2 * rng.randn(K))
    th_k = (th_base * torch.exp(d * rng.randn(K))).clamp(0.01, math.pi - 0.01)
    r = (r_k[labels] + 0.005 * rng.randn(R)).clamp(0.05, 0.995)
    th = (th_k[labels] * (1 + 0.02 * rng.randn(R))).clamp(0.01, math.pi - 0.01)
    n = torch.arange(2 * L, device=rng.device)
    h = r[:, None] ** n * torch.sin((n + 1) * th[:, None]) / torch.sin(th[:, None])
    h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-6)
    noise = rng.randn(R, 2 * L)
    nfft = 4 * L
    y = torch.fft.irfft(torch.fft.rfft(noise, nfft) * torch.fft.rfft(h, nfft), nfft)
    return y[:, L : 2 * L]  # drop burn-in


def gp(meta: Meta, labels: torch.Tensor, rng: Rng, d: float) -> torch.Tensor:
    R, L, K = meta.rows, meta.length, meta.n_classes
    kernel = rng.choice(["rbf", "exp", "periodic"])
    ls_base = rng.loguniform(0.01, 0.3) * L
    per_base = rng.loguniform(0.05, 0.5) * L
    t = torch.arange(L, device=rng.device, dtype=torch.float64)
    dist = (t[:, None] - t[None, :]).abs()
    x = torch.zeros(R, L, device=rng.device)
    for k in range(K):
        rows_k = (labels == k).nonzero().squeeze(1)
        if len(rows_k) == 0:
            continue
        ls = ls_base * math.exp(d * rng.randn().item())
        if kernel == "rbf":
            cov = torch.exp(-0.5 * (dist / ls) ** 2)
        elif kernel == "exp":
            cov = torch.exp(-dist / ls)
        else:
            per = per_base * math.exp(d * rng.randn().item())
            cov = torch.exp(-2 * torch.sin(math.pi * dist / per) ** 2 / (ls / L * 4 + 0.1) ** 2)
            cov = cov * torch.exp(-0.5 * (dist / (4 * per)) ** 2)
        cov = cov + 1e-3 * torch.eye(L, device=rng.device, dtype=torch.float64)
        chol = torch.linalg.cholesky(cov)
        z = rng.randn(len(rows_k), L).double()
        x[rows_k] = (z @ chol.T).float()
    return x


FAMILIES = {"sine": sine, "ar2": ar2, "gp": gp}


def generate(meta: Meta, labels: torch.Tensor, rng: Rng) -> torch.Tensor:
    R, L = meta.rows, meta.length
    fam = rng.choice(list(FAMILIES))
    d = meta.sep * rng.loguniform(0.02, 0.4) if meta.hard else rng.loguniform(0.05, 1.0)  # class separation
    x = FAMILIES[fam](meta, labels, rng, d)
    x = x / x.std().clamp_min(1e-6)
    if rng.bernoulli(0.3):  # shared trend, same for all classes
        t = torch.linspace(-1, 1, L, device=rng.device)
        x = x + rng.uniform(0.2, 1.0) * rng.randn(R, 1) * t
    return x + (meta.noise if meta.hard else 1.0) * rng.uniform(0.02, 0.5) * rng.randn(R, L)
