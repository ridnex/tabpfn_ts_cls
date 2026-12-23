"""Flat-root DAG: time series -> DAG (root -> intervals -> stats [-> stats of stats]) -> table -> TabPFN-3.

    python scripts/eval_flatdag.py --dataset P12 --split 1

Same DAG structure for every patient; 1 patient = 1 root = 1 table row.
  root     : the patient's series on a time grid, channels z-scored (train stats), NaN = missing.
             flat variants: all channels one after another -> one long array (C*T), like a flattened image.
  layer 1  : 256 random intervals (window length log-uniform, as in ours).
  layer 2  : one random stat per interval (mean, std, min, max, last, slope, count; real points only,
             NaN kept) -> 256 nodes  (= our interval questions).
  layer 3  : stats of stats: 32 random groups of 8 layer-2 nodes (standardized with train stats),
             nanmean + nanmax per group -> 64 nodes.
Variants (all on the same grid, members share seeds across variants):
  B      intervals inside one channel (C, T)           = ours on this grid (control)
  A      flat root, true flat windows (length from C*T) -> windows cross channels
  A2     flat root, window lengths as in B, start anywhere on the flat array (only crossing differs)
  *_L3   + layer 3 nodes in the table
Table = chosen nodes + static -> TabPFN-3 (1 estimator, all features); 8 members, probabilities averaged.
Grid: P12 = 48 hourly bins, P19 = 60 hourly slots, PAM = 600 steps (same as eval_dag.py).
Results -> results/flatdag_raindrop.csv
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
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "flatdag_raindrop.csv"
FIELDS = ["timestamp", "dataset", "method", "split", "members", "auroc", "auprc", "accuracy", "precision",
          "recall", "f1", "n_train", "n_test", "n_features", "feat_time", "tabpfn_time", "total_time",
          "gpu", "host", "notes"]
VARIANTS = ["B", "A", "A2", "B_L3", "A_L3", "A2_L3"]


def questions(variant, C, T, k, m):
    """Layer 1 + 2: (chan, start, end, stat) on the root of this variant. Same rng stream as ours."""
    from tsfm.model.intervals import sample_questions
    base = variant.split("_")[0]
    rng = np.random.default_rng(m)
    if base == "B":
        return sample_questions(C, T, k, rng)
    if base == "A":
        return sample_questions(1, C * T, k, rng)
    c, s, e, st = sample_questions(C, T, k, rng)  # A2: B's lengths, start anywhere on the flat array
    ln = e - s
    s2 = (np.random.default_rng(10_000 + m).random(k) * (C * T - ln + 1)).astype(int)
    return np.zeros(k, int), s2, s2 + ln, st


def layer3(F, n_tr, m, groups=32, size=8):
    """Stats of stats: random groups of layer-2 nodes (train-standardized) -> nanmean, nanmax."""
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(F[:n_tr], 0), np.nanstd(F[:n_tr], 0)
        Z = (F - np.nan_to_num(mu)) / np.where(np.nan_to_num(sd) > 0, sd, 1.0)
        g = np.stack([np.random.default_rng(20_000 + m).choice(F.shape[1], size, replace=False)
                      for _ in range(groups)])
        Zg = Z[:, g]  # (n, groups, size)
        return np.hstack([np.nanmean(Zg, 2), np.nanmax(Zg, 2)]).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--max-train", type=int, default=0, help="smoke test only")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    import eval_pyr
    from eval_dag import load
    from tsfm.model.intervals_gpu import IntervalGPU

    t_load = time.perf_counter()
    X, y, S, tr, te = load(args.dataset, args.split)
    if args.max_train and len(tr) > args.max_train:
        tr = np.random.default_rng(0).choice(tr, args.max_train, replace=False)
        te = te[:args.max_train // 4]
    mu = np.nan_to_num(np.nanmean(X[tr], axis=(0, 2), keepdims=True))
    sd = np.nan_to_num(np.nanstd(X[tr], axis=(0, 2), keepdims=True))
    Xn = ((np.concatenate([X[tr], X[te]]) - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    n_tr, (n, C, T) = len(tr), Xn.shape
    static = None if S.shape[1] == 0 else np.concatenate([S[tr], S[te]])
    load_time = time.perf_counter() - t_load
    roots = {"B": Xn, "A": Xn.reshape(n, 1, C * T)}
    yt, n_cls = y[te], int(y.max()) + 1
    base = {"dataset": args.dataset, "split": args.split, "n_train": len(tr), "n_test": len(te),
            "members": args.members, "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}

    for v in args.variants.split(","):
        t0 = time.perf_counter()
        G = IntervalGPU(roots["B" if v.startswith("B") else "A"])
        tables = []
        for m in range(args.members):
            F = G.features(questions(v, C, T, args.k, m))
            if v.endswith("_L3"):
                F = np.hstack([F, layer3(F, n_tr, m)])
            if static is not None:
                F = np.hstack([F, static])
            tables.append(F.astype(np.float32))
        del G
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        t_feat = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = 0.0
        for m, F in enumerate(tables):
            clf = eval_pyr.tabpfn(m, all_features=True, n_estimators=1).fit(F[:n_tr], y[tr])
            proba = proba + eval_pyr.predict_proba(clf, F[n_tr:])
        t_pfn = time.perf_counter() - t0
        P = proba / args.members
        pred = P.argmax(1)
        row = dict(base, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   method=f"flatdag_{v}_k{args.k}_m{args.members}" + (f"_{args.tag}" if args.tag else ""),
                   n_features=tables[0].shape[1], accuracy=accuracy_score(yt, pred),
                   precision=precision_score(yt, pred, average="macro", zero_division=0),
                   recall=recall_score(yt, pred, average="macro", zero_division=0),
                   f1=f1_score(yt, pred, average="macro"), feat_time=round(t_feat, 1),
                   tabpfn_time=round(t_pfn, 1), total_time=round(load_time + t_feat + t_pfn, 1),
                   notes=f"grid {C}x{T}, root {'per channel' if v.startswith('B') else f'flat 1x{C * T}'}, "
                         f"TabPFN-3 1 est all_features" + (" | SMOKE" if args.max_train else ""))
        if n_cls == 2:
            row.update(auroc=roc_auc_score(yt, P[:, 1]), auprc=average_precision_score(yt, P[:, 1]))
        out = Path(args.out)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[ok] {args.dataset} {row['method']} split {args.split} cols {row['n_features']} " +
              " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
              f" feat {t_feat:.1f}s tabpfn {t_pfn:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
