"""Frozen time-series foundation-model embeddings for the Raindrop data (P12 / P19 / PAM), once per dataset.

    PYTHONPATH=third_party_fm:src:scripts python scripts/fm_embed.py --dataset P12 --fm mantis
(third_party_fm FIRST: it holds transformers 4.46 + huggingface_hub 0.26 for momentfm; TabPFN is not used here)

Each sensor is sent alone (both models are univariate), resized to 512 steps by nearest slot
(slot i of 512 -> original slot floor(i * L / 512): P12 215 and P19 60 are repeated, PAM 600 subsampled).
  mantis  MantisV2 (paris-noah/MantisV2), layer 3 + 'combined' token (the paper's zero-shot setting), 512 / sensor.
          Missing slots forward-filled (leading gap back-filled with the first reading).
  moment  MOMENT-1-large (AutonLab), task 'embedding' (mean over patches), 1024 / sensor.
          Missing slots forward-filled as for Mantis (MOMENT's mask is per 8-step patch, a patch counts only if
          fully observed -> sparse series get NaN; checked 2026-11-22), full input mask.
A sensor never observed in a record -> the embedding of an all-zero series (computed once).
Embeddings do not depend on the split (no labels used).
-> results/fm_emb/{ds}_{fm}.npy  float16 (n_records, n_sensors, dim)
   results/fm_emb/{ds}_{fm}_time.json  load_s (weights -> GPU, after CUDA init) + embed_s (all records), read by eval_fm
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "fm_emb"
L_FM = 512


def resize(X: np.ndarray) -> np.ndarray:
    L = X.shape[-1]
    return X[..., (np.arange(L_FM) * L) // L_FM]


def ffill(v: np.ndarray) -> np.ndarray:
    """(m, L) forward fill along time; leading NaN back-filled with the first reading."""
    m = np.isfinite(v)
    idx = np.where(m, np.arange(v.shape[1]), -1)
    idx = np.maximum.accumulate(idx, 1)
    first = m.argmax(1)
    idx = np.where(idx < 0, first[:, None], idx)
    return np.take_along_axis(v, idx, 1)


class Mantis:
    dim = 512

    def __init__(self, dev):
        from mantis.architecture import MantisV2
        self.net = MantisV2(device=dev, return_transf_layer=2, output_token="combined").from_pretrained(
            "paris-noah/MantisV2").to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, v: np.ndarray, m: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.where(m, v, 0) if not m.any() else ffill(v)).float()
        return self.net(x[:, None, :].to(self.dev)).float().cpu().numpy()


class Moment:
    dim = 1024

    def __init__(self, dev):
        from momentfm import MOMENTPipeline
        self.net = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "embedding"})
        self.net.init()
        self.net = self.net.to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, v: np.ndarray, m: np.ndarray) -> np.ndarray:
        # MOMENT's input_mask is per PATCH (8 steps): a patch counts only if all 8 steps are observed, and the
        # embedding averages over counted patches -> sparse series have none -> 0/0 = NaN. So, like Mantis:
        # forward-fill and a full mask (the mask is meant for padding, not scattered missing values).
        x = torch.from_numpy(np.where(m, v, 0) if not m.any() else ffill(v)).float()[:, None, :].to(self.dev)
        mask = torch.ones(x.shape[0], x.shape[-1], device=self.dev)
        return self.net(x_enc=x, input_mask=mask).embeddings.float().cpu().numpy()


def main() -> int:
    from eval_raindrop import npz_path
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--fm", choices=["mantis", "moment"], required=True)
    p.add_argument("--batch", type=int, default=0, help="series per forward (default mantis 2048, moment 512)")
    p.add_argument("--limit", type=int, default=0, help="first N records only (smoke test; output gets a _test suffix)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = a.device
    X = np.load(npz_path(a.dataset))["X"].astype(np.float32)
    if a.limit:
        X = X[:a.limit]
    n, C, L = X.shape
    Xr = resize(X).reshape(n * C, L_FM)
    has = np.isfinite(Xr).any(1)
    print(f"{a.dataset} {a.fm}: {n} records x {C} sensors, L {L} -> {L_FM}; "
          f"{has.sum()} of {n * C} series observed ({has.mean():.1%})", flush=True)
    if dev == "cuda":
        torch.cuda.init()  # CUDA start-up not counted (same as our runs: device name read before the timer)
    t_load = time.perf_counter()
    fm = {"mantis": Mantis, "moment": Moment}[a.fm](dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    t_load = time.perf_counter() - t_load
    bs = a.batch or {"mantis": 2048, "moment": 512}[a.fm]
    E = np.empty((n * C, fm.dim), np.float16)
    t0 = time.perf_counter()
    zero = fm(np.zeros((1, L_FM), np.float32), np.zeros((1, L_FM), bool))
    E[~has] = zero.astype(np.float16)
    idx = np.flatnonzero(has)
    for k, i in enumerate(range(0, len(idx), bs)):
        j = idx[i:i + bs]
        v = Xr[j]
        E[j] = fm(v, np.isfinite(v)).astype(np.float16)
        if k % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  {i + len(j)}/{len(idx)} series, {el:.0f}s, eta {el / (i + len(j)) * (len(idx) - i - len(j)):.0f}s",
                  flush=True)
    t_emb = time.perf_counter() - t0
    assert np.isfinite(E).all(), "non-finite embeddings"
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.dataset}_{a.fm}{'_test' if a.limit else ''}.npy"
    np.save(f, E.reshape(n, C, fm.dim))
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    json.dump(dict(load_s=round(t_load, 1), embed_s=round(t_emb, 1), gpu=gpu, n_series=int(len(idx))),
              open(f.with_name(f.stem + "_time.json"), "w"))
    print(f"load {t_load:.1f}s  embed {t_emb:.1f}s", flush=True)
    print(f"saved {f} {E.reshape(n, C, fm.dim).shape} in {time.perf_counter() - t0:.0f}s "
          f"({len(idx) / (time.perf_counter() - t0):.0f} series/s) on {torch.cuda.get_device_name(0) if dev == 'cuda' else dev}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
