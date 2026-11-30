"""Frozen FM embeddings (scripts/fm_embed.py) + a classifier, Raindrop splits, P12 / P19 / PAM.

    PYTHONPATH=src:scripts python scripts/eval_fm.py --dataset P12 --fm mantis [--splits 1,2,3,4,5]
Table = per-sensor embeddings concatenated (n, sensors * dim), standardized on TRAIN, then PCA (fit on TRAIN)
to --pca columns (default 500, TabPFN-sized), + static (P12 / P19). Same table for both classifiers:
  tabpfn   TabPFN-3, our settings (all columns per estimator, TabPFN default 8 estimators), NaN kept
  logreg   sklearn LogisticRegression (lbfgs, C=1, max_iter 2000), static NaN -> train mean, standardized
One row per (classifier, split) appended to results/raindrop_{ds}.csv, method fm_{fm}_{clf}{tag}.
With --e2e (needs results/fm_emb/{ds}_{fm}_time.json): total_time = END TO END for one split =
  FM weights load + embedding of all records (once per dataset, from the json) + table + classifier
  (run one split per process, as our runs do, so TabPFN's weight load is counted every split).
Without --e2e: total_time = table + classifier only (the first V100 rows).
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FIELDS = ["timestamp", "method", "split", "auroc", "auprc", "accuracy", "precision", "recall", "f1", "n_train",
          "n_test", "n_features", "total_time", "gpu", "host", "notes"]


def table(E, S, tr, te, k):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    A = E.reshape(len(E), -1).astype(np.float32)
    sc = StandardScaler().fit(A[tr])
    pca = PCA(n_components=min(k, len(tr) - 1, A.shape[1]), svd_solver="randomized", random_state=0)
    Ztr = pca.fit_transform(sc.transform(A[tr]))
    Zte = pca.transform(sc.transform(A[te]))
    if S.shape[1]:
        Ztr, Zte = np.hstack([Ztr, S[tr]]), np.hstack([Zte, S[te]])
    return Ztr.astype(np.float32), Zte.astype(np.float32), float(pca.explained_variance_ratio_.sum())


def main() -> int:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    import eval_pyr
    from eval_raindrop import npz_path
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"], required=True)
    p.add_argument("--fm", choices=["mantis", "moment"], required=True)
    p.add_argument("--splits", default="1,2,3,4,5")
    p.add_argument("--pca", type=int, default=500)
    p.add_argument("--clfs", default="tabpfn,logreg")
    p.add_argument("--tag", default="", help="method suffix, e.g. _a100")
    p.add_argument("--e2e", action="store_true", help="add FM load + embed time (from the json) to total_time")
    a = p.parse_args()
    torch.cuda.init()  # CUDA start-up not counted (same as our runs)
    tj = ROOT / "results" / "fm_emb" / f"{a.dataset}_{a.fm}_time.json"
    fm_t = json.load(open(tj)) if a.e2e else dict(load_s=0.0, embed_s=0.0)
    d = np.load(npz_path(a.dataset))
    y, S = d["y"], d["static"].astype(np.float32)
    E = np.load(ROOT / "results" / "fm_emb" / f"{a.dataset}_{a.fm}.npy")
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    for split in map(int, a.splits.split(",")):
        tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
        t0 = time.perf_counter()
        Ztr, Zte, ev = table(E, S, tr, te, a.pca)
        t_tab = time.perf_counter() - t0
        for clf_name in a.clfs.split(","):
            t1 = time.perf_counter()
            if clf_name == "tabpfn":
                clf = eval_pyr.tabpfn(0, all_features=True).fit(Ztr, y[tr])
                proba = eval_pyr.predict_proba(clf, Zte)
            else:
                clf = make_pipeline(SimpleImputer(), StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=2000)).fit(Ztr, y[tr])
                proba = clf.predict_proba(Zte)
            yt, pred = y[te], proba.argmax(1)
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       method=f"fm_{a.fm}_{clf_name}{a.tag}", split=split, n_train=len(tr), n_test=len(te),
                       n_features=Ztr.shape[1], gpu=torch.cuda.get_device_name(0), host=socket.gethostname(),
                       total_time=round(fm_t["load_s"] + fm_t["embed_s"] + t_tab + time.perf_counter() - t1, 1),
                       notes=f"{a.fm} frozen embeddings {E.shape[1]}x{E.shape[2]} -> standardize + PCA {a.pca} "
                             f"(train, {ev:.1%} var) + static {S.shape[1]}; " +
                             (f"END TO END: fm load {fm_t['load_s']}s + embed {fm_t['embed_s']}s + table {t_tab:.1f}s "
                              f"+ clf {time.perf_counter() - t1:.1f}s" if a.e2e else "embedding time not included"))
            if proba.shape[1] == 2:
                row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
            row.update(accuracy=accuracy_score(yt, pred),
                       precision=precision_score(yt, pred, average="macro", zero_division=0),
                       recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"))
            new = not out.exists()
            fields = FIELDS if new else next(csv.reader(open(out, newline="")))  # keep the file's own columns
            with open(out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[ok] {a.dataset} {row['method']} split {split} " +
                  " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
                  f" time {row['total_time']}s (PCA var {ev:.1%})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
