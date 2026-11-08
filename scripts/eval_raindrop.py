"""P19 and PAM on the Raindrop protocol (5 official splits), same setup as eval_raindrop_p12.py.

    python scripts/eval_raindrop.py --dataset P19 --prep
    python scripts/eval_raindrop.py --dataset PAM --method interval --split 1 --iv-k 1024

Data: Raindrop's figshare P19data / PAMAP2data under data/raindrop_<ds>/raw (0 = not measured).
- P19: 38,803 patients, 34 variables x 60 hourly slots (after `length` = padding), 6 static
  features appended as columns; label = sepsis. Metrics AUROC / AUPRC.
- PAM: 5,333 segments, 17 sensors x 600 steps (60% of observations removed by Raindrop),
  no static; 8 activities. Metrics accuracy / macro precision / recall / F1.
Train rows are the TabPFN context; val unused (no tuning).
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
from eval_raindrop_p12 import eval_pyr_args, run_flat, safe_load  # noqa: E402

CFG = {
    "P19": dict(raw="raindrop_p19/raw/P19data", pt="PT_dict_list_6.npy", out="arr_outcomes_6.npy",
                split="phy19_split{k}_new.npy"),
    "PAM": dict(raw="raindrop_pam/raw/PAMAP2data", pt="PTdict_list.npy", out="arr_outcomes.npy",
                split="PAMAP2_split_{k}.npy"),
}


def npz_path(ds: str) -> Path:
    return ROOT / "data" / f"raindrop_{ds.lower()}" / f"{ds.lower()}_raindrop.npz"


def prep(ds: str) -> None:
    c = CFG[ds]
    raw = ROOT / "data" / c["raw"]
    P = safe_load(raw / "processed_data" / c["pt"])
    y = safe_load(raw / "processed_data" / c["out"])[:, -1].astype(int)
    if ds == "P19":
        X = np.stack([d["arr"].T for d in P]).astype(np.float32)  # (n, 34, 60)
        lengths = np.array([d["length"] for d in P])
        S = np.array([d["extended_static"] for d in P], dtype=np.float32)
    else:
        X = np.asarray(P, dtype=np.float32).transpose(0, 2, 1)  # (n, 17, 600)
        lengths = np.full(len(X), X.shape[-1])
        S = np.zeros((len(X), 0), np.float32)
    X[X == 0] = np.nan  # Raindrop: 0 = not measured
    pad = np.arange(X.shape[-1])[None, :] >= lengths[:, None]
    X = np.where(pad[:, None, :], np.nan, X)
    splits = {}
    for k in range(1, 6):
        tr, va, te = safe_load(raw / "splits" / c["split"].format(k=k))
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = map(np.asarray, (tr, va, te))
    np.savez_compressed(npz_path(ds), X=X, y=y, static=S, **splits)
    print(f"{ds}: X {X.shape} missing {np.isnan(X).mean():.3f} classes {np.bincount(y)} static {S.shape} "
          f"split1 {[len(splits[f's1_{p}']) for p in ('train', 'val', 'test')]}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(CFG), required=True)
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["interval", "rocketpfn", "flat"])
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--tag", default="")
    args, rest = p.parse_known_args()
    if args.prep:
        prep(args.dataset)
        return 0

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    import eval_pyr
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    eval_pyr.STUDENT = ea.student  # --student <ckpt>: distilled hybrid instead of TabPFN-3
    eval_pyr.NO_SHUFFLE = ea.no_feature_shuffle
    name = args.method + (f"_{args.tag}" if args.tag else "")
    d = np.load(npz_path(args.dataset))
    tr, te = d[f"s{args.split}_train"], d[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ea.static = (S[tr], S[te]) if S.shape[1] else None
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "split": args.split, "n_train": len(tr), "n_test": len(te),
           "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    t0 = time.perf_counter()
    run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn, "flat": run_flat}[args.method]
    proba = np.asarray(run(X[tr], y[tr], X[te], ea, row))
    yt, pred = y[te], proba.argmax(1)
    if args.dataset == "P19":
        row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
    row.update(accuracy=accuracy_score(yt, pred),
               precision=precision_score(yt, pred, average="macro", zero_division=0),
               recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"),
               total_time=round(time.perf_counter() - t0, 1))
    out = ROOT / "results" / f"raindrop_{args.dataset.lower()}.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "split", "auroc", "auprc", "accuracy",
                                          "precision", "recall", "f1", "n_train", "n_test", "n_features",
                                          "total_time", "gpu", "host", "notes"], extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {args.dataset} {name} split {args.split} " +
          " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
          f" time {row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
