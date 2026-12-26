"""Backblaze Drive Stats (daily SMART snapshots, data/backblaze/raw/data_Q{1,2}_2026.zip) -> data/backblaze/bbz.npz.

1 row = 1 drive alive at the cutoff (present on 2026-03-31, not failed that day).
Input: 12 SMART raw counters x 90 days (2026-01-01 .. 2026-03-31), NaN = no snapshot that day or counter not reported.
  channels: 1 read errors, 5 reallocated sectors, 7 seek errors, 9 power-on hours, 12 power cycles, 187 uncorrectable,
  188 command timeouts, 194 temperature, 196 reallocation events, 197 pending sectors, 198 offline uncorrectable, 199 CRC
Static: capacity in TB (1 column).
Kept: >= 30 observed days in the window.
Label 1 = failure == 1 on any day 2026-04-01 .. 2026-06-30 (Backblaze: failed or replaced for errors).
Label 0 = present on 2026-06-30 and never failed. Drives gone before 2026-06-30 without a failure (removed, migrated:
unknown outcome) are dropped.
Splits: 5 stratified random 80/10/10 (seed = split). Train rows are cut to 30,000 (TabPFN context size, as TS2C): all
train failures + random healthy drives (seed = split); val / test are untouched (natural failure rate).
s{k}_trainfull = all train rows of the 80 % part (full-context runs; s{k}_train is a subset of it).
"""
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "backblaze"
CH = [1, 5, 7, 9, 12, 187, 188, 194, 196, 197, 198, 199]
COLS = [f"smart_{c}_raw" for c in CH]
N_TRAIN = 30000


def names(q):
    with zipfile.ZipFile(D / "raw" / f"data_{q}_2026.zip") as z:
        return sorted(n for n in z.namelist() if n.endswith(".csv"))


def read(a):
    q, n, cols = a
    with zipfile.ZipFile(D / "raw" / f"data_{q}_2026.zip") as z, z.open(n) as f:
        d = pd.read_csv(f, usecols=["serial_number", "failure"] + cols, dtype={"serial_number": str})
    return n, d


def main():
    q1, q2 = names("Q1"), names("Q2")
    assert len(q1) == 90 and q1[-1].endswith("2026-03-31.csv") and q2[-1].endswith("2026-06-30.csv"), (len(q1), q1[-1], q2[-1])
    with zipfile.ZipFile(D / "raw" / "data_Q1_2026.zip") as z, z.open(q1[-1]) as f:
        last = pd.read_csv(f, usecols=["serial_number", "failure", "capacity_bytes", "model"], dtype={"serial_number": str})
    last = last[last.failure == 0].drop_duplicates("serial_number")
    ids = last.serial_number.to_numpy()
    ix = pd.Series(np.arange(len(ids)), ids)
    cap = (last.capacity_bytes.to_numpy() / 1e12).astype(np.float32)
    A = np.full((len(ids), len(CH), 90), np.nan, np.float32)
    with ProcessPoolExecutor(6) as p:
        for t, (n, d) in enumerate(p.map(read, [("Q1", n, COLS) for n in q1])):
            d = d.drop_duplicates("serial_number")
            j = ix.reindex(d.serial_number).to_numpy()
            ok = np.isfinite(j)
            A[j[ok].astype(int), :, t] = d.loc[ok, COLS].to_numpy(np.float32)
            print(f"  {n} {ok.sum()} cohort drives", flush=True) if t % 15 == 0 else None
        failed, alive_end = set(), None
        for n, d in p.map(read, [("Q2", n, []) for n in q2]):
            failed |= set(d.serial_number[d.failure == 1])
            if n.endswith("2026-06-30.csv"):
                alive_end = set(d.serial_number)
    fail = np.array([s in failed for s in ids])
    alive = np.array([s in alive_end for s in ids])
    nobs = np.isfinite(A).any(1).sum(1)
    keep = (fail | alive) & (nobs >= 30)
    print(f"cohort {len(ids)}: failed Q2 {fail.sum()}, censored (gone, no failure) {(~fail & ~alive).sum()}, "
          f"<30 days {(nobs < 30).sum()} -> kept {keep.sum()}")
    X, y, S = A[keep], fail[keep].astype(np.int64), cap[keep, None]
    from sklearn.model_selection import StratifiedShuffleSplit as SS
    out = {}
    for s in range(1, 6):
        tr, rest = next(SS(1, test_size=0.2, random_state=s).split(X[:, 0, 0], y))
        va, te = next(SS(1, test_size=0.5, random_state=s).split(rest, y[rest]))
        va, te = rest[va], rest[te]
        out[f"s{s}_trainfull"] = np.sort(tr)  # all train rows (full-context runs, --full-train)
        rng = np.random.default_rng(s)
        pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
        tr = np.sort(np.concatenate([pos, rng.choice(neg, N_TRAIN - len(pos), replace=False)]))
        out[f"s{s}_train"], out[f"s{s}_val"], out[f"s{s}_test"] = tr, np.sort(va), np.sort(te)
    np.savez_compressed(D / "bbz.npz", X=X, y=y, static=S, serial=ids[keep].astype(str), model=last.model.to_numpy()[keep].astype(str),
                        channels=np.array(COLS), **out)
    m = lambda v: np.isnan(X[v]).mean()  # noqa: E731
    print(f"X {X.shape}, failures {y.sum()} ({y.mean():.4%}); split1 train {len(out['s1_train'])} "
          f"({y[out['s1_train']].sum()} fail) val {len(out['s1_val'])} test {len(out['s1_test'])} "
          f"({y[out['s1_test']].sum()} fail); missing train {m(out['s1_train']):.3f} test {m(out['s1_test']):.3f}")
    print("missing per channel (all rows):", dict(zip(CH, np.isnan(X).mean((0, 2)).round(3))))


if __name__ == "__main__":
    sys.exit(main())
