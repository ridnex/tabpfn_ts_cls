"""PhysioNet 2012 set-a ("PhysioNet12" in GSNF / DBGL): in-hospital mortality, 37 time series + 9 static.

Raw open-access files (physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz + Outcomes-a.txt) in
data/physionet2012/raw. Layout as our Raindrop P12 npz: X (n, 37, L) with one slot per distinct
observation time of the patient (NaN = not measured), static (n, 9) = Age, Gender 0/1 one-hot, Height,
ICUType 1-4 one-hot, Weight (Raindrop's extended_static; -1 -> NaN). Records with no time-series
observation are dropped. Splits: 5 stratified random 80/10/10 (seed = split number), as in the papers.
    python scripts/prep_physionet12.py      -> data/physionet2012/pn12.npz
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "physionet2012" / "raw"
OUT = ROOT / "data" / "physionet2012" / "pn12.npz"
DESC = ("RecordID", "Age", "Gender", "Height", "ICUType", "Weight")


def read(path: Path):
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    # descriptors sit among the 00:00 rows (order varies); the first 00:00 Weight is the
    # admission descriptor, later Weight rows are measurements
    desc = {p: -1.0 for p in DESC}
    obs = []
    for t, p, v in rows:
        if v == "":
            continue
        if p in DESC[:5] or (p == "Weight" and t == "00:00" and "w" not in desc):
            desc[p] = float(v)
            desc["w" if p == "Weight" else p] = float(v)
            continue
        h, m = t.split(":")
        obs.append((int(h) * 60 + int(m), p, float(v)))
    assert desc["RecordID"] > 0, path
    return desc, obs


def main() -> None:
    y_of = {}
    with open(RAW / "Outcomes-a.txt") as f:
        for r in csv.DictReader(f):
            y_of[int(r["RecordID"])] = int(r["In-hospital_death"])
    recs = [read(p) for p in sorted((RAW / "set-a").glob("*.txt"))]
    recs = [(d, o) for d, o in recs if o]
    params = sorted({p for _, o in recs for _, p, _ in o})
    pix = {p: i for i, p in enumerate(params)}
    L = max(len({t for t, _, _ in o}) for _, o in recs)
    n = len(recs)
    X = np.full((n, len(params), L), np.nan, np.float32)
    S = np.full((n, 9), np.nan, np.float32)
    y = np.empty(n, int)
    ids = np.empty(n, int)
    T = np.zeros((n, L), np.float32)  # minutes since admission of each slot (0 after the stay)
    lengths = np.empty(n, int)
    for i, (d, o) in enumerate(recs):
        times = sorted({t for t, _, _ in o})
        T[i, :len(times)] = times
        lengths[i] = len(times)
        slot = {t: j for j, t in enumerate(times)}
        acc: dict = {}
        for t, p, v in o:
            acc.setdefault((pix[p], slot[t]), []).append(v)
        for (c, j), vs in acc.items():
            X[i, c, j] = np.mean(vs)
        g, icu = d["Gender"], d["ICUType"]
        S[i] = [d["Age"], float(g == 0), float(g == 1), d["Height"] if d["Height"] > 0 else np.nan,
                *(float(icu == k) for k in (1, 2, 3, 4)), d["Weight"] if d["Weight"] > 0 else np.nan]
        ids[i] = int(d["RecordID"])
        y[i] = y_of[ids[i]]
    splits = {}
    idx = np.arange(n)
    for k in range(1, 6):
        tr, rest = train_test_split(idx, test_size=0.2, stratify=y, random_state=k)
        va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=k)
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = tr, va, te
    np.savez_compressed(OUT, X=X, y=y, static=S, record_id=ids, params=np.array(params), times=T,
                        lengths=lengths, **splits)
    print(f"PN12: X {X.shape} missing {np.isnan(X).mean():.3f} pos {y.mean():.4f} static {S.shape} "
          f"params {len(params)} split1 {[len(splits[f's1_{p}']) for p in ('train', 'val', 'test')]}")


if __name__ == "__main__":
    main()
