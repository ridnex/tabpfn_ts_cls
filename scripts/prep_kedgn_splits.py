"""KEDGN / DBGL fixed splits on our P12 / P19 / PhysioNet (set-a) npz -> new split files (others untouched).

    python scripts/prep_kedgn_splits.py

KEDGN train.py uses ONE split per dataset (5 runs = 5 seeds): P12 data/P12/splits/phy12_split1.npy,
P19 data/P19/splits/phy19_split1_new.npy (= our Raindrop split 1), PhysioNet data/physionet/splits/phy12_split5.npy
(indices into KEDGN's 3,997-record list; mapped to our pn12.npz rows by RecordID). s1..s5 all = that split.
-> data/raindrop_p12/p12_kedgn_splits.npz, data/raindrop_p19/p19_kedgn_splits.npz,
   data/physionet2012/pn12_kedgn_splits.npz. Aggregates only.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
K = Path("/ibex/user/zharkyy/third_party_src/KEDGN/data")


def save(out, tr, va, te, n, y):
    assert len(np.unique(np.concatenate([tr, va, te]))) == len(tr) + len(va) + len(te) == n
    assert not out.exists(), f"{out} exists"
    np.savez_compressed(out, **{f"s{k}_{p}": a for k in range(1, 6) for p, a in zip(("train", "val", "test"), (tr, va, te))})
    print(f"{out.name}: train {len(tr)} val {len(va)} test {len(te)}  pos rate train {y[tr].mean():.3f} test {y[te].mean():.3f}")


for ds, f in (("p12", "P12/splits/phy12_split1.npy"), ("p19", "P19/splits/phy19_split1_new.npy")):
    d = np.load(ROOT / "data" / f"raindrop_{ds}" / f"{ds}_raindrop.npz")
    tr, va, te = (np.asarray(a, np.int64) for a in np.load(K / f, allow_pickle=True))
    if ds == "p12":  # KEDGN P12 = Raindrop processed data, same record order as ours
        assert np.array_equal(np.load(K / "P12/processed_data/arr_outcomes.npy")[:, -1], d["y"])
    save(ROOT / "data" / f"raindrop_{ds}" / f"{ds}_kedgn_splits.npz", tr, va, te, len(d["y"]), d["y"])

pn = np.load(ROOT / "data" / "physionet2012" / "pn12.npz")
kid = np.load(K / "physionet/processed_data/arr_outcomes.npy")  # col 0 RecordID, last col in-hospital death
row = {int(r): i for i, r in enumerate(pn["record_id"])}
m = np.array([row[int(r)] for r in kid[:, 0]])
assert np.array_equal(pn["y"][m], kid[:, -1])
tr, va, te = (m[np.asarray(a, np.int64)] for a in np.load(K / "physionet/splits/phy12_split5.npy", allow_pickle=True))
save(ROOT / "data" / "physionet2012" / "pn12_kedgn_splits.npz", tr, va, te, len(pn["y"]), pn["y"])
