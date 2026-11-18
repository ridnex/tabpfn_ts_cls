"""Our Raindrop setting -> the input files of the official GSNF code (third_party/GSNF, ICML 2026).

GSNF reads <root>/{train,validation,test}.npz with times [N,T], values / mask [N,T,V], lengths,
labels, static (+ optional raw_values / raw_times for its summary features). Per dataset and
Raindrop split k (PN12: our 5 stratified 80/10/10 splits) we write data/gsnf/<ds>/s<k>/:
  times      : (t + 0.1) / (T_max + 0.1) as in IVP-VAE (GSNF's backbone; t > 0 marks real rows),
               T_max = 48 h (P12, PN12) / 60 h (P19); padding rows 0
  values     : z-score per variable with TRAIN observed mean / std (IVP-VAE used train+val, and
               train+val+test for the test set; we use train only), 0 where missing
  raw_values : the raw values (0 where missing), raw_times = minutes (P12, PN12) / hours (P19)
  static     : Raindrop extended_static, -1 = missing (as in the Raindrop files; P12 / PN12 9,
               P19 6). GSNF's summary features re-order a 9-dim static like Raindrop's.
    python scripts/prep_gsnf.py --datasets P12 P19 PN12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "data" / "gsnf"


def raw_times(ds: str):
    """(n, L) observation time of each slot in native units + (n,) lengths, same row order as the npz."""
    if ds == "PN12":
        from eval_raindrop import npz_path
        d = np.load(npz_path("PN12"))
        return d["times"].astype(np.float64), d["lengths"], 2880.0
    from eval_raindrop_p12 import safe_load
    if ds == "P12":
        from eval_raindrop_p12 import RAW
        P = safe_load(RAW / "processed_data" / "PTdict_list.npy")
        tmax = 2880.0  # minutes, first 48 h
    else:
        from eval_raindrop import CFG
        P = safe_load(ROOT / "data" / CFG["P19"]["raw"] / "processed_data" / CFG["P19"]["pt"])
        tmax = 60.0  # hours
    T = np.stack([np.asarray(p["time"], np.float64).ravel() for p in P])
    return T, np.array([int(p["length"]) for p in P]), tmax


def load(ds: str):
    if ds == "P12":
        from eval_raindrop_p12 import NPZ as path
    else:
        from eval_raindrop import npz_path
        path = npz_path(ds)
    return np.load(path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["P12", "P19", "PN12"])
    a = p.parse_args()
    for ds in a.datasets:
        d = load(ds)
        X = np.swapaxes(d["X"], 1, 2).astype(np.float64)                   # (n, L, V)
        y, S = d["y"], np.nan_to_num(d["static"].astype(np.float32), nan=-1.0)
        T, lengths, tmax = raw_times(ds)
        assert T.shape == X.shape[:2], (T.shape, X.shape)
        valid = np.arange(X.shape[1])[None, :] < lengths[:, None]
        M = np.isfinite(X) & valid[..., None]
        for k in range(1, 6):
            tr = d[f"s{k}_train"]
            obs = np.where(M[tr], X[tr], np.nan)
            with np.errstate(invalid="ignore"):
                mu = np.nan_to_num(np.nanmean(obs, (0, 1)))
                sd = np.nan_to_num(np.nanstd(obs, (0, 1)), nan=1.0)
            sd = np.where(sd > 0, sd, 1.0)
            out = OUT / ds / f"s{k}"
            out.mkdir(parents=True, exist_ok=True)
            for name, part in (("train", "train"), ("validation", "val"), ("test", "test")):
                idx = d[f"s{k}_{part}"]
                m = M[idx]
                raw = np.where(m, X[idx], 0.0)
                z = np.where(m, (raw - mu) / sd, 0.0)
                t = np.where(valid[idx], (T[idx] + 0.1) / (tmax + 0.1), 0.0)
                np.savez(out / f"{name}.npz", times=t.astype(np.float32), values=z.astype(np.float32),
                         mask=m.astype(np.float32), lengths=lengths[idx], labels=y[idx].astype(np.float32),
                         static=S[idx], raw_values=raw, raw_times=np.where(valid[idx], T[idx], 0.0),
                         ids=np.asarray(idx, np.int64))
        print(f"{ds}: X {X.shape} static {S.shape} pos {y.mean():.3f} T_max {tmax} "
              f"-> {OUT / ds}/s1..s5 (train {len(d['s1_train'])} val {len(d['s1_val'])} test {len(d['s1_test'])})",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
