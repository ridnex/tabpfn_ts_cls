"""Stats baseline of Nie, Wu & Kuo, arXiv 2602.19531 ("A Statistical Approach for Modeling Irregular
Multivariate Time Series with Missing Observations"), on the Raindrop protocol (no static).

Features (Sec. 2.1), 4 per variable from real observations only, time axis dropped:
  mean of observed values      (no observation -> the variable's mean over all training observations)
  std of observed values       (population std; no observation -> 0)
  mean change between consecutive observed values           (< 2 observations -> 0)
  std of those changes (population, over the n-1 pairs)      (< 2 observations -> 0)
Classifiers:
  stats_xgb    : XGBoost 100 trees, max depth 5, learning rate 0.1 (Sec. 2.2), CPU
  stats_tabpfn : the same features, TabPFN-3 defaults (GPU)
Features on CPU (numpy) for both. Raindrop split k (train / test). Static features (P12 9, P19 6,
PAM none) are appended as extra columns by default (our default setting); --no-static as in the paper.
One row per run in results/stats_baseline.csv (metrics + feature / fit / predict / total time).
    python scripts/eval_stats.py --dataset P12 --method stats_xgb --split 1
"""
from __future__ import annotations

import argparse
import csv
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "results" / "stats_baseline.csv"


def stats_features(X: np.ndarray, global_mean: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """X (n, C, L) with NaN = missing -> (n, 4C): per variable [mean, std, mean change, std change].
    Row chunks keep the float64 temporaries small (cache friendly)."""
    return np.concatenate([_stats(X[i:i + chunk], global_mean) for i in range(0, len(X), chunk)])


def _stats(X: np.ndarray, global_mean: np.ndarray) -> np.ndarray:
    m = np.isfinite(X)
    v = np.where(m, X, 0.0).astype(np.float64)
    cnt = m.sum(-1)
    n = np.maximum(cnt, 1)
    mean = v.sum(-1) / n
    std = np.sqrt((np.where(m, v - mean[..., None], 0.0) ** 2).sum(-1) / n)
    mean = np.where(cnt > 0, mean, global_mean[None, :])
    std = np.where(cnt > 0, std, 0.0)
    # consecutive observed pairs: each observed point minus the previous observed point
    t = np.arange(X.shape[-1])
    last = np.maximum.accumulate(np.where(m, t, -1), axis=-1)            # last observed index <= t
    prev = np.concatenate([np.full(last.shape[:-1] + (1,), -1), last[..., :-1]], -1)  # < t
    ok = m & (prev >= 0)
    d = np.where(ok, v - np.take_along_axis(v, np.maximum(prev, 0), -1), 0.0)
    npair = ok.sum(-1)
    k = np.maximum(npair, 1)
    dmean = d.sum(-1) / k
    dstd = np.sqrt((np.where(ok, d - dmean[..., None], 0.0) ** 2).sum(-1) / k)
    dmean = np.where(npair > 0, dmean, 0.0)
    dstd = np.where(npair > 0, dstd, 0.0)
    return np.stack([mean, std, dmean, dstd], -1).reshape(len(X), -1).astype(np.float32)


def load(ds: str, split: int):
    if ds == "P12":
        from eval_raindrop_p12 import NPZ as path
    else:
        from eval_raindrop import npz_path
        path = npz_path(ds)
    d = np.load(path)
    tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
    S = d["static"]
    return d["X"][tr], d["y"][tr], d["X"][te], d["y"][te], S[tr], S[te]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "PN12"], required=True)
    p.add_argument("--method", choices=["stats_xgb", "stats_tabpfn"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--no-static", action="store_true", help="drop the static columns (paper setting)")
    p.add_argument("--drop-ratio", type=float, default=0.0,
                   help="leave fixed sensors out of the test set (0.1..0.5), train untouched; same sets as "
                        "eval_raindrop*.py. A removed sensor has no observation -> paper rule (train mean, 0, 0, 0)")
    p.add_argument("--drop-mode", choices=["ranked", "random"], default="ranked",
                   help="ranked = Raindrop IG density ranking; random = KEDGN/DBGL uniform fixed set (seed = split)")
    a = p.parse_args()
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    Xtr, ytr, Xte, yte, Str, Ste = load(a.dataset, a.split)
    if a.drop_ratio > 0:
        from eval_raindrop_p12 import drop_sensors
        Xte, gone = drop_sensors(Xte, a.dataset, a.drop_ratio, a.drop_mode, a.split)
        print(f"drop_ratio={a.drop_ratio} {a.drop_mode} fixed sensors {gone}", flush=True)
    nj = len(os.sched_getaffinity(0))

    t0 = time.perf_counter()
    with np.errstate(invalid="ignore"):
        gm = np.nanmean(np.swapaxes(Xtr, 0, 1).reshape(Xtr.shape[1], -1), 1)  # per-variable train mean
    gm = np.nan_to_num(gm)
    Ftr, Fte = stats_features(Xtr, gm), stats_features(Xte, gm)
    if Str.shape[1] and not a.no_static:  # static as extra columns, NaN kept (XGBoost / TabPFN handle it)
        Ftr = np.hstack([Ftr, Str]).astype(np.float32)
        Fte = np.hstack([Fte, Ste]).astype(np.float32)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    if a.method == "stats_xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, n_jobs=nj, random_state=0)
        clf.fit(Ftr, ytr)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = clf.predict_proba(Fte)
        device = f"CPU x{nj}"
    else:
        import torch
        import eval_pyr
        clf = eval_pyr.tabpfn(0).fit(Ftr, ytr)
        torch.cuda.synchronize()
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = eval_pyr.predict_proba(clf, Fte)
        torch.cuda.synchronize()
        device = torch.cuda.get_device_name(0)
    t_pred = time.perf_counter() - t0

    pred = proba.argmax(1)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": a.dataset,
           "method": a.method + ("_nostatic" if a.no_static else "") + (f"_{a.tag}" if a.tag else ""), "split": a.split,
           "n_train": len(ytr), "n_test": len(yte), "n_features": Ftr.shape[1]}
    if proba.shape[1] == 2:
        row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
    row.update(accuracy=accuracy_score(yte, pred),
               precision=precision_score(yte, pred, average="macro", zero_division=0),
               recall=recall_score(yte, pred, average="macro", zero_division=0),
               f1=f1_score(yte, pred, average="macro"),
               feat_time=round(t_feat, 3), fit_time=round(t_fit, 3), predict_time=round(t_pred, 3),
               total_time=round(t_feat + t_fit + t_pred, 3), device=device, host=socket.gethostname())
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "dataset", "method", "split", "auroc", "auprc",
                                          "accuracy", "precision", "recall", "f1", "n_train", "n_test",
                                          "n_features", "feat_time", "fit_time", "predict_time",
                                          "total_time", "device", "host"])
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {a.dataset} {row['method']} split {a.split} " +
          " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
          f" | feat {t_feat:.2f}s fit {t_fit:.2f}s predict {t_pred:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
