"""MIMIC-III in-hospital mortality exactly as KEDGN / DBGL (21,107 stays, 16 variables, fixed split).

    python scripts/prep_mimic3_kedgn.py <mimic3-benchmarks in-hospital-mortality dir>

Pipeline (KEDGN README): mimic3-benchmarks create_in_hospital_mortality + mimic3models.split_train_val
-> ExpectationMax/medical_ts_datasets MIMICMortalityReader, reproduced here without TensorFlow:
  - listfiles train / val / test (benchmark train split into train + val by resources/valset.csv)
  - 32 blacklisted stays dropped (> 1000 time points), 21,139 -> 21,107
  - every row of the episode file (< 48 h) = one time slot at its own `Hours` (irregular; KEDGN T = 292)
  - the 16 KEDGN variables (17 benchmark variables minus Height, which is a demographic KEDGN does not use);
    GCS text -> score with the reader's replacement tables (verbal ET/Trach = 0); other values as written
  - no static features (KEDGN returns None for mimic3)
Split: one fixed train / val / test; s1..s5 all equal it (the 5 runs differ by method seed + dropped sensors).
Prints aggregates only. -> data/mimic3/mimic3_kedgn.npz (git-ignored)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mimic3" / "mimic3_kedgn.npz"
VARS = ["Weight", "Heart Rate", "Mean blood pressure", "Diastolic blood pressure", "Systolic blood pressure",
        "Oxygen saturation", "Respiratory rate", "Capillary refill rate", "Glucose", "pH", "Temperature",
        "Fraction inspired oxygen", "Glascow coma scale eye opening", "Glascow coma scale motor response",
        "Glascow coma scale total", "Glascow coma scale verbal response"]  # = KEDGN mimic3_variables.json order
GCS = {
    "Glascow coma scale eye opening": {"1 No Response": 1, "None": 1, "2 To pain": 2, "To Pain": 2,
                                       "3 To speech": 3, "To Speech": 3, "4 Spontaneously": 4, "Spontaneously": 4},
    "Glascow coma scale motor response": {"1 No Response": 1, "No response": 1, "2 Abnorm extensn": 2,
                                          "Abnormal extension": 2, "3 Abnorm flexion": 3, "Abnormal Flexion": 3,
                                          "4 Flex-withdraws": 4, "Flex-withdraws": 4, "5 Localizes Pain": 5,
                                          "Localizes Pain": 5, "6 Obeys Commands": 6, "Obeys Commands": 6},
    "Glascow coma scale verbal response": {"No Response-ETT": 0, "1.0 ET/Trach": 0, "1 No Response": 1,
                                           "No Response": 1, "2 Incomp sounds": 2, "Incomprehensible sounds": 2,
                                           "3 Inapprop words": 3, "Inappropriate Words": 3, "4 Confused": 4,
                                           "Confused": 4, "5 Oriented": 5, "Oriented": 5}}
BLACKLIST = {f"{x}_timeseries.csv" for x in (
    "73129_episode2 48123_episode2 76151_episode2 41493_episode1 65565_episode1 55205_episode1 41861_episode1 "
    "58242_episode4 54073_episode1 46156_episode1 55639_episode1 89840_episode1 43459_episode1 10694_episode2 "
    "51078_episode2 90776_episode1 89223_episode1 12831_episode2 80536_episode1 78515_episode1 62239_episode2 "
    "58723_episode1 40187_episode1 79337_episode1 51177_episode1 70698_episode1 48935_episode1 54353_episode2 "
    "19223_episode2 58854_episode1 80345_episode1 48380_episode1").split()}


def read_stay(path: Path):
    d = pd.read_csv(path)
    for c, rep in GCS.items():
        d[c] = pd.to_numeric(d[c].astype(str).replace(rep), errors="coerce")  # 'nan' -> NaN
    v = d[VARS].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    return d["Hours"].to_numpy(np.float32), v


def main() -> int:
    ihm = Path(sys.argv[1])
    parts = {}
    for name, sub in (("train", "train"), ("val", "train"), ("test", "test")):
        lf = pd.read_csv(ihm / f"{name}_listfile.csv")
        lf = lf[~lf.stay.isin(BLACKLIST)]
        parts[name] = [(ihm / sub / s, int(yv)) for s, yv in zip(lf.stay, lf.y_true)]
        print(f"  {name}: {len(lf):,} stays", flush=True)
    items = [it for n in ("train", "val", "test") for it in parts[n]]
    series = [read_stay(p) for p, _ in items]
    T = max(len(t) for t, _ in series)
    X = np.full((len(items), len(VARS), T), np.nan, np.float32)
    times = np.full((len(items), T), np.nan, np.float32)
    for i, (t, v) in enumerate(series):
        X[i, :, :len(t)], times[i, :len(t)] = v.T, t
    y = np.array([yv for _, yv in items])
    n_tr, n_va = len(parts["train"]), len(parts["val"])
    idx = np.arange(len(y))
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    splits = {f"s{k}_{q}": a for k in range(1, 6) for q, a in (("train", tr), ("val", va), ("test", te))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=X, y=y, static=np.zeros((len(y), 0), np.float32), times=times,
                        variables=np.array(VARS), **splits)
    obs = np.isfinite(X)
    real = np.isfinite(times)
    print(f"MIMIC3-KEDGN: X {X.shape} (n, vars, max rows) missing over real rows {1 - obs.sum() / (real.sum() * len(VARS)):.3f}"
          f"  mortality {y.mean():.3f} (n={len(y):,})  train/val/test {len(tr):,}/{len(va):,}/{len(te):,}"
          f"  test mortality {y[te].mean():.3f}  rows/stay median {int(np.median(real.sum(1)))}")
    print("  observed per var (frac of stays with >=1):",
          {v[:12]: round(float(obs[:, i].any(1).mean()), 2) for i, v in enumerate(VARS)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
