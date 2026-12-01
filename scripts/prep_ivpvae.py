"""IVP-VAE processed CSV (MIMIC-IV or eICU) -> Raindrop-style npz, split exactly as IVP-VAE / GSNF.

    python scripts/prep_ivpvae.py mimic4 <work>/data/mimic4/processed/mimic4_full_dataset.csv <...>/mortality_labels.csv
    python scripts/prep_ivpvae.py eicu   <work>/processed/eicu_data.csv <work>/processed/eicu_labels.csv

Rows = the CSV rows (one per distinct minute, irregular), values where Mask_k == 1 else NaN; 48 h window
(Time <= 2879 min, GSNF: first 48 h). No static. Split = experiments/data_mimic.filter_tvt: ids observed before and
after 1440 min, train_test_split(ids, train 0.8, random_state=seed, shuffle) then 0.5 / 0.5, seeds 1..5 = s1..s5
(not stratified, per stay / admission ID). Prints aggregates only. -> data/<ds>/<ds>_ivpvae.npz (git-ignored)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TIME_MAX, NEXT_START = 2879, 1440


def main() -> int:
    ds, data_csv, label_csv = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    df = pd.read_csv(data_csv, index_col=0)
    df.index.name = "ID"
    ids_selected = set(df.loc[df["Time"] < NEXT_START].index.unique()) & set(df.loc[df["Time"] > NEXT_START].index.unique())
    df = df.loc[list(ids_selected)]  # filter_tvt, same order
    if TIME_MAX < df["Time"].max():
        df = df.loc[df["Time"] <= TIME_MAX]
    ids = df.index.unique()
    vcols = sorted([c for c in df.columns if c.startswith("Value_")], key=lambda c: int(c[6:]))
    mcols = ["Mask_" + c[6:] for c in vcols]
    lab = pd.read_csv(label_csv).drop_duplicates("ID").set_index("ID")["labels"].astype(int)
    assert set(ids) <= set(lab.index), "ids without label"

    df = df.sort_values("Time", kind="stable")
    pos = df.groupby(level=0, sort=False).cumcount().to_numpy()
    row = pd.Index(ids).get_indexer(df.index)
    T = int(pos.max()) + 1
    vals = np.where(df[mcols].to_numpy() > 0, df[vcols].to_numpy(np.float32), np.nan).astype(np.float32)
    X = np.full((len(ids), len(vcols), T), np.nan, np.float32)
    X[row, :, pos] = vals
    times = np.full((len(ids), T), np.nan, np.float32)
    times[row, pos] = df["Time"].to_numpy(np.float32)
    y = lab.loc[ids].to_numpy()

    splits = {}
    for k in range(1, 6):
        tr, vt = train_test_split(ids, train_size=0.8, random_state=k, shuffle=True)
        va, te = train_test_split(vt, train_size=0.5, random_state=k, shuffle=True)
        ix = pd.Index(ids)
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = (ix.get_indexer(a) for a in (tr, va, te))
    out = ROOT / "data" / ds / f"{ds}_ivpvae.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, static=np.zeros((len(y), 0), np.float32), times=times, **splits)
    real = np.isfinite(times)
    n_rows = real.sum(1)
    print(f"{ds} (IVP-VAE): X {X.shape} (n, vars, max rows)  stays {len(y):,}  positive {y.mean():.4f}  missing over real "
          f"rows {1 - np.isfinite(X).sum() / (real.sum() * len(vcols)):.4f}  rows/stay median {int(np.median(n_rows))} "
          f"p99 {int(np.percentile(n_rows, 99))}  split1 {[len(splits[f's1_{q}']) for q in ('train', 'val', 'test')]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
