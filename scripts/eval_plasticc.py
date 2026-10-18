"""PLAsTiCC (astronomical light curves, naturally irregular): train set -> DDF test chunk.

    python scripts/eval_plasticc.py --prep
    python scripts/eval_plasticc.py --method interval
    python scripts/eval_plasticc.py --method rocketpfn --rocket-no-norm

Data: Zenodo 2539456 (unblinded PLAsTiCC) under data/plasticc/raw: train light curves +
metadata (7,848 objects, 14 classes) and test chunk 01 (the DDF test objects).
Each object: 6 passbands (ugrizy) observed at irregular MJD times, different per band.
Grid: time relative to the object's peak flux, [-1095, +1095] days in 3-day bins
(NaN-mean flux per bin, NaN where nothing was observed) -> (n, 6, 730); outside dropped.
Static columns: hostgal_photoz, hostgal_photoz_err, distmod, mwebv (no spec-z, no true_*).
Test objects of classes absent from train (99 = 991..995) are left out.
Metrics: accuracy, macro F1, balanced accuracy, PLAsTiCC weighted log-loss (weight 2 for
classes 15 and 64, 1 otherwise; class-mean then weighted mean).
Train rows are the TabPFN context; no tuning.
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RAW = ROOT / "data" / "plasticc" / "raw"
NPZ = ROOT / "data" / "plasticc" / "plasticc_ddf.npz"
OUT = ROOT / "results" / "plasticc.csv"
STATIC = ["hostgal_photoz", "hostgal_photoz_err", "distmod", "mwebv"]
SPAN, BIN = 1095.0, 3.0


def grid(lc, ids):
    """Light curves (object_id, mjd, passband, flux) -> (n, 6, L) peak-centred NaN grid."""
    import pandas as pd
    L = int(2 * SPAN / BIN)
    lc = lc[lc.object_id.isin(ids)]
    peak = lc.loc[lc.groupby("object_id").flux.idxmax(), ["object_id", "mjd"]].set_index("object_id").mjd
    t = lc.mjd.to_numpy() - peak.reindex(lc.object_id).to_numpy()
    b = np.floor((t + SPAN) / BIN).astype(int)
    ok = (b >= 0) & (b < L)
    row = pd.Index(ids).get_indexer(lc.object_id)
    S = np.zeros((len(ids), 6, L)); N = np.zeros((len(ids), 6, L))
    np.add.at(S, (row[ok], lc.passband.to_numpy()[ok], b[ok]), lc.flux.to_numpy()[ok])
    np.add.at(N, (row[ok], lc.passband.to_numpy()[ok], b[ok]), 1)
    with np.errstate(invalid="ignore"):
        return (S / N).astype(np.float32)


def prep() -> None:
    import pandas as pd
    mtr = pd.read_csv(RAW / "plasticc_train_metadata.csv.gz")
    mte = pd.read_csv(RAW / "plasticc_test_metadata.csv.gz")
    ytr_col = "target" if "target" in mtr else "true_target"
    yte_col = "true_target" if "true_target" in mte else "target"
    lte = pd.read_csv(RAW / "plasticc_test_lightcurves_01.csv.gz")
    mte = mte[mte.object_id.isin(lte.object_id.unique())]
    mte = mte[mte[yte_col].isin(mtr[ytr_col].unique())]
    ltr = pd.read_csv(RAW / "plasticc_train_lightcurves.csv.gz")
    print(f"columns train lc {list(ltr.columns)} meta {list(mtr.columns)}", flush=True)
    Xtr, Xte = grid(ltr, mtr.object_id.to_numpy()), grid(lte, mte.object_id.to_numpy())
    np.savez_compressed(NPZ, Xtr=Xtr, ytr=mtr[ytr_col].to_numpy(), Str=mtr[STATIC].to_numpy(np.float32),
                        Xte=Xte, yte=mte[yte_col].to_numpy(), Ste=mte[STATIC].to_numpy(np.float32),
                        ddf_te=mte.ddf_bool.to_numpy())
    print(f"train {Xtr.shape} test {Xte.shape} (ddf {mte.ddf_bool.mean():.2f}) "
          f"observed {np.isfinite(Xtr).mean():.3f} classes {np.unique(mtr[ytr_col])}", flush=True)


def weighted_logloss(y, proba, classes):
    w = np.where(np.isin(classes, [15, 64]), 2.0, 1.0)
    p = np.clip(proba / proba.sum(1, keepdims=True), 1e-15, 1)
    ll, ws = 0.0, 0.0
    for j, c in enumerate(classes):
        m = y == c
        if m.any():
            ll += w[j] * -np.log(p[m, j]).mean()
            ws += w[j]
    return ll / ws


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["interval", "rocketpfn"])
    p.add_argument("--tag", default="")
    args, rest = p.parse_known_args()
    if args.prep:
        prep()
        return 0

    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    import eval_pyr
    from eval_raindrop_p12 import eval_pyr_args
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    d = np.load(NPZ)
    classes, ytr = np.unique(d["ytr"], return_inverse=True)
    ea.static = (d["Str"], d["Ste"])
    name = args.method + ("_nonorm" if args.method == "rocketpfn" and ea.rocket_no_norm else "") \
        + (f"_{args.tag}" if args.tag else "")
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "n_train": len(ytr), "n_test": len(d["yte"]), "gpu": torch.cuda.get_device_name(0),
           "host": socket.gethostname()}
    print(f"[run] {name} train {d['Xtr'].shape} test {d['Xte'].shape}", flush=True)
    t0 = time.perf_counter()
    run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn}[args.method]
    proba = np.asarray(run(d["Xtr"], ytr, d["Xte"], ea, row))
    y, pred = d["yte"], classes[proba.argmax(1)]
    row.update(accuracy=accuracy_score(y, pred), f1_macro=f1_score(y, pred, average="macro"),
               balanced_accuracy=balanced_accuracy_score(y, pred),
               w_logloss=weighted_logloss(y, proba, classes),
               total_time=round(time.perf_counter() - t0, 1))
    for k in ("feature_time", "tabpfn_time"):
        row[k] = round(row.get(k, 0.0), 1)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "accuracy", "f1_macro", "balanced_accuracy",
                                          "w_logloss", "n_train", "n_test", "n_features", "feature_time",
                                          "tabpfn_time", "total_time", "gpu", "host", "notes"],
                           extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    np.savez(ROOT / "results" / f"plasticc_{name}_proba.npz", proba=proba, y=y, classes=classes)
    print(f"[ok] {name} acc {row['accuracy']:.4f} f1 {row['f1_macro']:.4f} bacc "
          f"{row['balanced_accuracy']:.4f} wlogloss {row['w_logloss']:.4f} time {row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
