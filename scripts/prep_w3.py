"""3W (Petrobras, real wells only) -> data/w3/w3.npz, fixed windows so that file length cannot leak the class.

Window = 3600 s of the 27 sensors, 10 s means -> (27, 360), NaN kept. Windows do not overlap; at most 10 per file
(evenly chosen). Label = class at the last second (transient 10x -> x). Classes seen in < 5 wells are dropped.
5 splits: StratifiedGroupKFold by well (no well in both train and test); no val.
"""
import glob
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W, STEP, MAX_WIN, MIN_WELLS = 3600, 10, 10, 5


def one(f):
    d = pd.read_parquet(f)
    V = sorted(c for c in d.columns if c not in ("class", "state"))
    A = d[V].to_numpy(dtype=np.float64, na_value=np.nan)
    bad = np.abs(A) > 1e12  # physically impossible (pressures are ~1e7 Pa): sensor error -> missing
    A[bad] = np.nan
    c = d["class"].to_numpy(dtype=np.float32, na_value=np.nan)
    ends = [e for e in range(len(A), W - 1, -W) if np.isfinite(c[e - 1])]
    if len(ends) > MAX_WIN:
        ends = [ends[i] for i in np.linspace(0, len(ends) - 1, MAX_WIN).round().astype(int)]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for e in ends:
            out.append(np.nanmean(A[e - W:e].reshape(W // STEP, STEP, -1), 1).T.astype(np.float32))
    well = int(os.path.basename(f).split("_")[0].split("-")[1])
    return out, [int(c[e - 1]) % 100 for e in ends], well, f, V, len(A), int(bad.sum())


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    files = sorted(glob.glob(str(ROOT / "data/w3/real/*/*.parquet")))
    with Pool(10) as p:
        R = p.map(one, files, chunksize=8)
    assert len({tuple(r[4]) for r in R}) == 1
    fc = np.array([int(r[3].split("/")[-2]) for r in R]); fl = np.array([r[5] for r in R])
    print("file length in s, median by folder class:", {int(k): int(np.median(fl[fc == k])) for k in np.unique(fc)})
    print("impossible values set to missing:", sum(r[6] for r in R), "in", sum(r[6] > 0 for r in R), "files")
    X = np.stack([w for r in R for w in r[0]])
    y0 = np.array([c for r in R for c in r[1]])
    g = np.array([r[2] for r in R for _ in r[1]])
    fid = np.array([i for i, r in enumerate(R) for _ in r[1]])
    print("windows", X.shape, "files without a window", sum(not r[1] for r in R))
    keep = []
    for k in np.unique(y0):
        nw = len(np.unique(g[y0 == k])); ok = nw >= MIN_WELLS
        print(f"  class {k}: {(y0 == k).sum()} windows, {nw} wells{'' if ok else '  -> dropped'}")
        if ok:
            keep.append(k)
    m = np.isin(y0, keep); X, y0, g, fid = X[m], y0[m], g[m], fid[m]
    y = np.searchsorted(keep, y0)
    splits = {}
    never = np.isnan(X).all(-1)
    for s, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g), 1):
        splits[f"s{s}_train"], splits[f"s{s}_val"], splits[f"s{s}_test"] = tr, np.zeros(0, int), te
        assert not set(g[tr]) & set(g[te])
        rf = RandomForestClassifier(500, class_weight="balanced", n_jobs=10, random_state=0).fit(never[tr], y[tr])
        f1 = f1_score(y[te], rf.predict(never[te]), average="macro")
        maj = f1_score(y[te], np.full(len(te), np.bincount(y[tr]).argmax()), average="macro")
        print(f"split {s}: {len(tr)}/{len(te)} windows, wells {len(set(g[tr]))}/{len(set(g[te]))}, missing "
              f"{100 * np.isnan(X[tr]).mean():.1f}/{100 * np.isnan(X[te]).mean():.1f}%, test classes "
              f"{np.bincount(y[te], minlength=len(keep))}, macro-F1 missing-pattern only {f1:.3f}, majority {maj:.3f}", flush=True)
    np.savez_compressed(ROOT / "data/w3/w3.npz", X=X, y=y, static=np.zeros((len(X), 0), np.float32), well=g, file_id=fid,
                        classes=np.array(keep), sensors=np.array(R[0][4]), **splits)
    print("saved", X.shape, "classes", [int(k) for k in keep])


if __name__ == "__main__":
    sys.exit(main())
