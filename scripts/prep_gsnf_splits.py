"""GSNF / IVP-VAE split style on our Raindrop P12 / P19 records -> new split files (Raindrop splits untouched).

    python scripts/prep_gsnf_splits.py

All records of data/raindrop_{p12,p19}/{ds}_raindrop.npz. Seeds 1..5: train_test_split(ids, train_size=0.8,
shuffle=True, random_state=seed), then the rest 50/50 with the same seed (not stratified), as scripts/prep_ivpvae.py.
-> data/raindrop_{ds}/{ds}_gsnf_splits.npz with s{k}_train / s{k}_val / s{k}_test (row indices). Aggregates only.
"""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

for ds in ("p12", "p19"):
    y = np.load(ROOT / "data" / f"raindrop_{ds}" / f"{ds}_raindrop.npz")["y"]
    ids = np.arange(len(y))
    splits = {}
    for k in range(1, 6):
        tr, vt = train_test_split(ids, train_size=0.8, random_state=k, shuffle=True)
        va, te = train_test_split(vt, train_size=0.5, random_state=k, shuffle=True)
        assert len(np.unique(np.concatenate([tr, va, te]))) == len(y)
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = tr, va, te
        print(f"{ds} s{k}: train {len(tr)} val {len(va)} test {len(te)}  "
              f"pos rate train {y[tr].mean():.3f} test {y[te].mean():.3f}")
    out = ROOT / "data" / f"raindrop_{ds}" / f"{ds}_gsnf_splits.npz"
    assert not out.exists(), f"{out} exists"
    np.savez_compressed(out, **splits)
    print("saved", out)
