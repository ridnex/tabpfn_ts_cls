"""GSNF / IVP-VAE split style on our Raindrop P12 / P19 and PhysioNet12 (set-a, pn12.npz) records -> new split files (Raindrop splits untouched).

    python scripts/prep_gsnf_splits.py

All records of data/raindrop_{p12,p19}/{ds}_raindrop.npz. Seeds 1..5: train_test_split(ids, train_size=0.8,
shuffle=True, random_state=seed), then the rest 50/50 with the same seed (not stratified), as scripts/prep_ivpvae.py.
-> data/raindrop_{ds}/{ds}_gsnf_splits.npz, data/physionet2012/pn12_gsnf_splits.npz (existing files skipped) with s{k}_train / s{k}_val / s{k}_test (row indices). Aggregates only.
"""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

for ds, d in (("p12", "raindrop_p12"), ("p19", "raindrop_p19"), ("pn12", "physionet2012")):
    npz = ROOT / "data" / d / (f"{ds}_raindrop.npz" if ds != "pn12" else "pn12.npz")
    out = ROOT / "data" / d / f"{ds}_gsnf_splits.npz"
    if out.exists():
        print("exists, skipped", out)
        continue
    y = np.load(npz)["y"]
    ids = np.arange(len(y))
    splits = {}
    for k in range(1, 6):
        tr, vt = train_test_split(ids, train_size=0.8, random_state=k, shuffle=True)
        va, te = train_test_split(vt, train_size=0.5, random_state=k, shuffle=True)
        assert len(np.unique(np.concatenate([tr, va, te]))) == len(y)
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = tr, va, te
        print(f"{ds} s{k}: train {len(tr)} val {len(va)} test {len(te)}  "
              f"pos rate train {y[tr].mean():.3f} test {y[te].mean():.3f}")
    np.savez_compressed(out, **splits)
    print("saved", out)
