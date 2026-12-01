"""Other "time series -> table -> TabPFN" methods on the Raindrop protocol (P12 / P19 / PAM), NO filling.

    python scripts/eval_featpfn.py --dataset P12 --split 1 --method masht
    python scripts/eval_featpfn.py --dataset P19 --split 1 --method ts2_c22
    python scripts/eval_featpfn.py --dataset P12 --split 1 --method ts2_mr --mr-kernels 6250

Methods (features; then TabPFN-3 fully default: 8 estimators, 200-col cap, auto-scaling ON):
- masht   : MASHT (arXiv 2607.19234): MultiRocket + Hydra, budget 2000 features (n >= 1000) split 1000 / 1000,
            each on raw + first difference. Masked GPU versions (src/tsfm/model/masht_gpu.py).
- ts2_c22 : TS2TabPFN C22-TabPFN (arXiv 2608.04174): aeon catch22 per channel, concatenated. No filling:
            each sensor's REAL readings in time order (gaps ignored); < 3 readings -> NaN. Label-free, so
            computed once per dataset and cached (data/raindrop_<ds>/c22_<ds>.npy).
- ts2_mr  : TS2TabPFN MultiROCKET-TabPFN: MultiRocket, aeon default n_kernels=6250 (49,728 features),
            or --mr-kernels for a smaller budget. Masked GPU version.
Static columns appended (as for every method; PAM has none). Results -> results/raindrop_{p12,p19,pam}.csv.
Metrics: binary AUROC / AUPRC; PAM (8 classes) accuracy / macro precision / recall / F1 (as eval_raindrop.py).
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from eval_raindrop import npz_path  # noqa: E402


def catch22_real(X: np.ndarray, n_jobs: int) -> np.ndarray:
    """(n, C, L) -> (n, C*22): aeon catch22 (defaults) on each sensor's real readings only."""
    from aeon.transformations.collection.feature_based import Catch22
    n, C, _ = X.shape
    out = np.full((n * C, 22), np.nan, np.float32)
    series, where = [], []
    for i in range(n):
        for c in range(C):
            v = X[i, c][np.isfinite(X[i, c])]
            if len(v) >= 3:
                series.append(v[None].astype(np.float64))
                where.append(i * C + c)
    for a in range(0, len(series), 200_000):  # chunks keep joblib memory bounded
        out[where[a:a + 200_000]] = Catch22(n_jobs=n_jobs).fit_transform(series[a:a + 200_000])
    return out.reshape(n, C * 22)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--method", choices=["masht", "ts2_c22", "ts2_mr"], required=True)
    p.add_argument("--budget", type=int, default=2000, help="masht: total features (half MultiRocket, half Hydra)")
    p.add_argument("--mr-kernels", type=int, default=6250, help="ts2_mr: aeon MultiRocket n_kernels")
    p.add_argument("--tag", default="")
    p.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 6)))
    args = p.parse_args()

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from tabpfn import TabPFNClassifier

    from tsfm.model.masht_gpu import MaskedHydra, MaskedMultiRocket

    d = np.load(npz_path(args.dataset))
    tr, te = d[f"s{args.split}_train"], d[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    Xtr, Xte = X[tr], X[te]
    t0 = time.perf_counter()
    if args.method == "masht":
        n_all = len(tr) + len(te)
        budget = 10_000 if n_all < 1000 else args.budget
        mr_k = max(84, budget // 2 // 8)  # aeon n_kernels -> 8 * 84 * (n_kernels // 84) features
        g = MaskedHydra.groups_for_budget(budget // 2, X.shape[-1])
        mr, hy = MaskedMultiRocket(n_kernels=mr_k, seed=args.split).fit(Xtr), MaskedHydra(n_groups=g, seed=args.split).fit(Xtr)
        Ftr = np.hstack([mr.transform(Xtr), hy.transform(Xtr)])
        Fte = np.hstack([mr.transform(Xte), hy.transform(Xte)])
        info = f"MASHT masked: MultiRocket n_kernels={mr_k} + Hydra g={g} k=8 (budget {budget})"
    elif args.method == "ts2_mr":
        mr = MaskedMultiRocket(n_kernels=args.mr_kernels, seed=args.split).fit(Xtr)
        Ftr, Fte = mr.transform(Xtr), mr.transform(Xte)
        info = f"TS2 MultiROCKET masked n_kernels={args.mr_kernels}"
    else:
        cache = npz_path(args.dataset).parent / f"c22_{args.dataset.lower()}.npy"
        tc = time.perf_counter()
        tfile = cache.with_suffix(".time")
        if cache.exists():
            F = np.load(cache)
        else:
            F = catch22_real(X, args.n_jobs)
            np.save(cache, F)
            tfile.write_text(f"{time.perf_counter() - tc:.1f} {args.n_jobs}")
        c22_s, c22_j = tfile.read_text().split()
        print(f"  catch22 all {F.shape}: computed once in {c22_s}s on {c22_j} CPUs", flush=True)
        Ftr, Fte = F[tr], F[te]
        info = (f"TS2 catch22 on real readings (aeon defaults), <3 readings -> NaN; computed once for the whole "
                f"dataset in {c22_s}s on {c22_j} CPUs (NOT in feat time)")
    torch.cuda.empty_cache()
    tf = time.perf_counter() - t0
    if S.shape[1]:
        Ftr, Fte = np.hstack([Ftr, S[tr]]), np.hstack([Fte, S[te]])
    Ftr, Fte = Ftr.astype(np.float32), Fte.astype(np.float32)
    print(f"  features {Ftr.shape} nan {np.isnan(Ftr).mean():.3f} in {tf:.0f}s", flush=True)
    t1 = time.perf_counter()
    clf = TabPFNClassifier(device="cuda", random_state=0, ignore_pretraining_limits=True).fit(Ftr, y[tr])
    proba = np.concatenate([clf.predict_proba(Fte[i:i + 10000]) for i in range(0, len(Fte), 10000)])
    tp = time.perf_counter() - t1
    name = args.method + (f"_{args.tag}" if args.tag else "")
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method=name,
               split=args.split, n_train=len(tr), n_test=len(te),
               n_features=Ftr.shape[1], total_time=round(time.perf_counter() - t0, 1),
               gpu=torch.cuda.get_device_name(0), host=socket.gethostname(),
               notes=f"{info}; NaN kept; TabPFN default (estimators used {clf.n_estimators_}); "
                     f"feat {tf:.1f}s tabpfn {tp:.1f}s")
    yt, pred = y[te], proba.argmax(1)
    if proba.shape[1] == 2:  # binary (P12, P19): AUROC / AUPRC, as before
        row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
    else:  # PAM: as eval_raindrop.py
        row.update(accuracy=accuracy_score(yt, pred), precision=precision_score(yt, pred, average="macro", zero_division=0),
                   recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"))
    out = ROOT / "results" / f"raindrop_{args.dataset.lower()}.csv"
    with open(out, newline="") as f:
        fields = next(csv.reader(f))
    with open(out, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)
    print(f"[ok] {args.dataset} {name} split {args.split} "
          + " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row)
          + f" time {row['total_time']}s (feat {tf:.0f}s, tabpfn {tp:.0f}s, est {clf.n_estimators_})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
