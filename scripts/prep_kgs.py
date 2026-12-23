"""Kansas oil / gas lease production (KGS monthly archives in data/kgs/raw) -> data/kgs/kgs.npz.

1 row = 1 lease: 1 channel x 96 months (2010-01 .. 2017-12), reported monthly production (oil bbl or gas MCF),
NaN = no report. Static: gas (1) / oil (0). Kept: >= 12 reports and at least one report in 2017.
Label 1 = stopped: no report at all from 2019-01 to the end of the archive (2026). A lease silent in 2018 that
comes back later is 0. 5 stratified random 80/10/10 splits (seed = split), val unused.
"""
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "kgs"


def read(a):
    k, dec = a
    n = f"{k}_leases_{dec}"
    with zipfile.ZipFile(D / "raw" / f"{n}.zip") as z, z.open(f"{n}.txt") as f:
        d = pd.read_csv(f, usecols=["LEASE_KID", "MONTH-YEAR", "PRODUCTION"], dtype=str, encoding="latin1")
    my = d["MONTH-YEAR"].str.extract(r"^(-?\d+)-(\d{4})$").astype(float)
    ok = my[0].between(1, 12)  # month 0 / -1 = yearly / cumulative values
    return pd.DataFrame(dict(id=d.LEASE_KID[ok], t=((my[1][ok] - 2010) * 12 + my[0][ok] - 1).astype(int),
                             v=pd.to_numeric(d.PRODUCTION[ok], errors="coerce"), gas=k == "gas"))


def main():
    from sklearn.model_selection import StratifiedShuffleSplit as SS
    with ProcessPoolExecutor(4) as p:
        R = pd.concat(p.map(read, [(k, d) for k in ("oil", "gas") for d in ("2010_2019", "2020_present")]))
    R = R[R.t >= 0]
    ids = np.sort(R.id.unique()); ix = pd.Series(np.arange(len(ids)), ids)
    q = R.groupby(["id", "t"]).v.sum(min_count=1).reset_index()
    A = np.full((len(ids), R.t.max() + 1), np.nan, np.float32); A[ix[q.id].to_numpy(), q.t] = q.v
    O = np.isfinite(A)
    keep = O[:, 84:96].any(1) & (O[:, :96].sum(1) >= 12)
    y = (~O[:, 108:].any(1))[keep].astype(np.int64); X = A[keep, None, :96]
    S = R.groupby("id").gas.first().reindex(ids).to_numpy(np.float32)[keep, None]
    out = {}
    for s in range(1, 6):
        tr, o = next(SS(1, train_size=.8, random_state=s).split(y, y))
        a, b = next(SS(1, train_size=.5, random_state=s).split(o, y[o]))
        out[f"s{s}_train"], out[f"s{s}_val"], out[f"s{s}_test"] = tr, o[a], o[b]
        assert len(set(tr) | set(o)) == len(y)
        print(f"split {s}: {len(tr)}/{len(a)}/{len(b)} missing {100 * np.isnan(X[tr]).mean():.1f}/{100 * np.isnan(X[o[b]]).mean():.1f}% stopped {y[tr].mean():.3f}/{y[o[b]].mean():.3f}")
    np.savez_compressed(D / "kgs.npz", X=X, y=y, static=S, lease=ids[keep].astype(str), **out)
    print("saved", X.shape, "stopped", y.sum(), "value min/max", np.nanmin(X), np.nanmax(X), "gas", int(S.sum()))


if __name__ == "__main__":
    sys.exit(main())
