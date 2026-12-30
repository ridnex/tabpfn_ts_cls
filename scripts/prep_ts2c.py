"""TimeSen2Crop (Sentinel-2 pixels, Austria) -> data/timesen2crop/ts2c.npz.

Daily grid 2017-09-01 .. 2018-08-31 (9 bands x 365), only clear observations (flag 0) kept, rest NaN.
Split by tile: test 33UVP (all pixels), val 33TWN (unused, not stored), train = other 2017/18 tiles; 2019 tile ignored.
5 "splits" = 5 random train samples (seed = split) of --n-train rows, as class-balanced as possible; same test set.
"""
import argparse
import re
import sys
import zipfile
from collections import defaultdict
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data" / "timesen2crop"
ZIP, DAY0, TEST, VAL = D / "raw" / "TimeSen2Crop.zip", date(2017, 9, 1), "33UVP", "33TWN"
ZF = None


def init():
    ZF.fp = open(ZIP, "rb")  # own file handle per process


def read(job):
    names, T = job
    V = np.zeros((len(names), T, 9), np.float32); F = np.full((len(names), T), 255, np.uint8); ok = np.ones(len(names), bool)
    for i, n in enumerate(names):
        t = ZF.read(n).decode().replace("\r", "").strip().split("\n", 1)
        a = np.fromstring(t[1].replace("\n", ","), sep=",") if len(t) == 2 else np.zeros(0)
        if t[0].count(",") != 9 or a.size != 10 * T:
            ok[i] = False
            continue
        a = a.reshape(T, 10); V[i] = a[:, :9]; F[i] = a[:, 9]
    return V, F, ok


def balanced(y, n, rng):
    """n rows, equal per class; classes with fewer rows give all, the rest is shared by the others."""
    cnt = np.bincount(y); take = np.zeros_like(cnt); left, open_ = n, [c for c in range(len(cnt)) if cnt[c]]
    while open_:
        q = left // len(open_); small = [c for c in open_ if cnt[c] <= q]
        if not small:
            for c in open_:
                take[c] = q
            break
        for c in small:
            take[c] = cnt[c]; left -= cnt[c]; open_.remove(c)
    return np.sort(np.concatenate([rng.choice(np.where(y == c)[0], take[c], replace=False) for c in range(len(cnt))]))


def main():
    global ZF
    p = argparse.ArgumentParser(); p.add_argument("--n-train", type=int, default=30000)
    p.add_argument("--full", action="store_true", help="all 822,843 train pixels (s1 only) -> ts2c_full.npz")
    a = p.parse_args()
    ZF = zipfile.ZipFile(ZIP)
    files, dates = defaultdict(list), {}
    for n in ZF.namelist():
        q = n.split("/")
        if re.fullmatch(r"\d+\.csv", q[-1]) and len(q) >= 3:
            files[q[-3], int(q[-2])].append(n)
        elif q[-1].endswith(".csv"):
            dates[q[-2]] = [date(*map(int, m)) for m in re.findall(r"(20\d\d)[-/_]?(\d\d)[-/_]?(\d\d)", ZF.read(n).decode())]
    tiles = sorted({t for t, _ in files if not t.startswith("2019")})
    print("tiles", {t: len(dates[t]) for t in tiles}, flush=True)
    Vs, Fs, ys, ts, days = [], [], [], [], {}
    with Pool(10, init) as pool:
        for t in tiles:
            days[t] = np.array([(d - DAY0).days for d in dates[t]]); T = len(days[t])
            assert days[t].min() >= 0 and days[t].max() < 365 and len(set(days[t])) == T, (t, days[t])
            jobs, lab = [], []
            for c in range(16):
                f = files.get((t, c), [])
                for i in range(0, len(f), 1000):
                    jobs.append((f[i:i + 1000], T)); lab.append(np.full(len(f[i:i + 1000]), c))
            R = pool.map(read, jobs, chunksize=1); ok = np.concatenate([r[2] for r in R])
            V, F, y = np.concatenate([r[0] for r in R])[ok], np.concatenate([r[1] for r in R])[ok], np.concatenate(lab)[ok]
            print(f"{t}: {len(y)} series, {T} dates, bad files {(~ok).sum()}, not clear {100 * (F != 0).mean():.1f}%", flush=True)
            Vs.append(V); Fs.append(F); ys.append(y); ts.append(np.full(len(y), t))
    y, tile = np.concatenate(ys), np.concatenate(ts)
    role = np.where(tile == TEST, "test", np.where(tile == VAL, "val", "train"))
    tot = {r: [0, 0, 0] for r in ("train", "val", "test")}
    for F, t in zip(Fs, tiles):
        r = "test" if t == TEST else "val" if t == VAL else "train"
        tot[r][0] += (F != 0).sum(); tot[r][1] += F.size; tot[r][2] += len(F)
    for r, (b, n, m) in tot.items():
        print(f"{r}: {m} series, dates not clear {100 * b / n:.2f}%, empty cells on the daily grid {100 * (1 - (n - b) / (365 * m)):.2f}%, "
              f"classes {np.bincount(y[role == r], minlength=16)}", flush=True)
    tr_all, te = np.where(role == "train")[0], np.where(role == "test")[0]
    S = [tr_all[balanced(y[tr_all], a.n_train, np.random.default_rng(s))] for s in range(1, 6)]
    va = np.where(role == "val")[0] if a.full else np.zeros(0, int)
    if a.full:  # context-size test: the whole train pool, one "split"; val tile 33TWN kept as s1_val (MTM early stopping)
        S = [tr_all]
    rows = np.unique(np.concatenate(S + [va, te]))
    X = np.full((len(rows), 9, 365), np.nan, np.float32); start = 0
    for V, F, t in zip(Vs, Fs, tiles):
        k = np.where((rows >= start) & (rows < start + len(V)))[0]; i = rows[k] - start; start += len(V)
        if len(k):
            Z = np.full((len(k), 365, 9), np.nan, np.float32)
            Z[:, days[t]] = np.where((F[i] == 0)[..., None], V[i], np.nan); X[k] = Z.transpose(0, 2, 1)
    out = {}
    for s, tr in enumerate(S, 1):
        out[f"s{s}_train"], out[f"s{s}_val"], out[f"s{s}_test"] = np.searchsorted(rows, tr), np.searchsorted(rows, va), np.searchsorted(rows, te)
        print(f"split {s}: train {len(tr)} test {len(te)} train classes {np.bincount(y[tr], minlength=16)}, empty "
              f"{100 * np.isnan(X[out[f's{s}_train']]).mean():.2f}%", flush=True)
    np.savez_compressed(D / ("ts2c_full_tmp.npz" if a.full else "ts2c.npz"), X=X, y=y[rows], static=np.zeros((len(rows), 0), np.float32), tile=tile[rows], **out)
    if a.full:  # atomic swap: queued jobs never see a half-written file
        (D / "ts2c_full_tmp.npz").replace(D / "ts2c_full.npz")
    print("saved", X.shape)


if __name__ == "__main__":
    sys.exit(main())
