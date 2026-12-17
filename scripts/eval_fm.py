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
With --drop: hidden-sensor test (0, 10..50 %, random fixed sensors, seed = split, test records only; same sets as
eval_featpfn_drop.py). Both FMs encode each sensor alone, and a never-observed sensor gets the embedding of an
all-zero series, so hiding a sensor = replacing its test embedding by that fixed vector (results/fm_emb/{fm}_zero.npy,
read from the P12 cache); the other sensors' embeddings do not change. Scaler / PCA / classifier fitted once on
train; methods fm_{fm}_{clf}{tag}_{drop0|rdropNN}.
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


def table(E, S, tr, te, k, Etes=None):
    """Etes: optional list of test embedding arrays (n_te, C, dim) -> list of test tables (same scaler / PCA)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    A = E.reshape(len(E), -1).astype(np.float32)
    sc = StandardScaler().fit(A[tr])
    pca = PCA(n_components=min(k, len(tr) - 1, A.shape[1]), svd_solver="randomized", random_state=0)
    Ztr = pca.fit_transform(sc.transform(A[tr]))
    if S.shape[1]:
        Ztr = np.hstack([Ztr, S[tr]])

    def te_table(Et):
        Z = pca.transform(sc.transform(Et.reshape(len(Et), -1).astype(np.float32)))
        return (np.hstack([Z, S[te]]) if S.shape[1] else Z).astype(np.float32)
    Zte = [te_table(Et) for Et in Etes] if Etes is not None else te_table(A[te])
    return Ztr.astype(np.float32), Zte, float(pca.explained_variance_ratio_.sum())


def main() -> int:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    import eval_pyr
    from eval_raindrop import drop_sensors, npz_path
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--fm", choices=["mantis", "moment"], required=True)
    p.add_argument("--splits", default="1,2,3,4,5")
    p.add_argument("--pca", type=int, default=500)
    p.add_argument("--clfs", default="tabpfn,logreg")
    p.add_argument("--tag", default="", help="method suffix, e.g. _a100")
    p.add_argument("--e2e", action="store_true", help="add FM load + embed time (from the json) to total_time")
    p.add_argument("--drop", action="store_true", help="hidden-sensor test, 0 and 10..50 %% (see top)")
    a = p.parse_args()
    if torch.cuda.is_available():
        torch.cuda.init()  # CUDA start-up not counted (same as our runs)
    tj = ROOT / "results" / "fm_emb" / f"{a.dataset}_{a.fm}_time.json"
    fm_t = json.load(open(tj)) if a.e2e else dict(load_s=0.0, embed_s=0.0)
    d = np.load(npz_path(a.dataset))
    y, S = d["y"], d["static"].astype(np.float32)
    E = np.load(ROOT / "results" / "fm_emb" / f"{a.dataset}_{a.fm}.npy")
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    levels = [0, 10, 20, 30, 40, 50] if a.drop else [None]
    if a.drop:
        zero = np.load(ROOT / "results" / "fm_emb" / f"{a.fm}_zero.npy")
        X = d["X"]
    for split in map(int, a.splits.split(",")):
        tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
        t0 = time.perf_counter()
        if a.drop:
            Etes = []
            for r in levels:
                Et = np.array(E[te])
                gone = drop_sensors(X[te], a.dataset, r / 100, "random", split)[1]
                Et[:, gone, :] = zero
                Etes.append(Et)
            Ztr, Ztes, ev = table(E, S, tr, te, a.pca, Etes)
            del Etes
        else:
            Ztr, Zte, ev = table(E, S, tr, te, a.pca)
            Ztes = [Zte]
        t_tab = time.perf_counter() - t0
        for clf_name in a.clfs.split(","):
          t1 = time.perf_counter()
          if clf_name == "tabpfn":
              clf = eval_pyr.tabpfn(0, all_features=True).fit(Ztr, y[tr])
              probas = np.split(eval_pyr.predict_proba(clf, np.concatenate(Ztes)), len(Ztes))
          else:
              clf = make_pipeline(SimpleImputer(), StandardScaler(),
                                  LogisticRegression(C=1.0, max_iter=2000)).fit(Ztr, y[tr])
              probas = [clf.predict_proba(Z) for Z in Ztes]
          for r, proba in zip(levels, probas):
            sfx = "" if r is None else ("_drop0" if r == 0 else f"_rdrop{r}")
            yt, pred = y[te], proba.argmax(1)
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       method=f"fm_{a.fm}_{clf_name}{a.tag}{sfx}", split=split, n_train=len(tr), n_test=len(te),
                       n_features=Ztr.shape[1], gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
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
