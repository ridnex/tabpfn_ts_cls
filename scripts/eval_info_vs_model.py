"""Information vs model: do we beat RocketPFN because of the TABLE or because of TabPFN?

    python scripts/eval_info_vs_model.py --dataset P12 --split 1

Tables (each method exactly as its reference run in results/raindrop_*.csv):
  ours    256-8-1: 8 members x 256 random questions (seed = member) + static, NaN kept
          (as eval_pyr.run_interval; ref interval_k256_m8e1_gpu)
  rocket  RocketPFN no fill (masked), 1 group: aeon Rocket kernels (1000, random_state 0), partial
          convolution on observed points only, (ppv, max) per kernel + static = 2009 / 2006 cols
          (as eval_pyr.run_rocketpfn --rocket-no-norm --rocket-masked --groups 1;
          ref rocketpfn_masked_g1_gpu_v100: P12 85.8, P19 89.6 AUROC)
  both    rocket columns + ours member i columns (no TabPFN: too wide)
Models:
  tabpfn3  ours: TabPFN-3 all features, 1 estimator per member (= ours); rocket: TabPFN-3 default
           (= RocketPFN reference, reproducibility check)
  xgboost  100 trees, depth 5, lr 0.1, hist, NaN native
  logreg   L2 (C = 1) on z-score (train), NaN -> 0, + 0/1 missing flags
  ridge    RidgeClassifierCV(alphas 1e-3..1e3) on the same filled table (ROCKET's own classifier);
           score = decision_function
Members (8 for ours / both, 1 for rocket) averaged (proba, or decision value for ridge).
-> results/info_vs_model.csv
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_rotate import NPZ, prep_b  # noqa: E402

OUT = ROOT / "results" / "info_vs_model.csv"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="CPU, small subset, no TabPFN, nothing written")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from aeon.transformations.collection.convolution_based import Rocket
    from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from tsfm.model.intervals import STATS, sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU
    from tsfm.model.rocket_gpu import RocketGPU

    d = np.load(NPZ[a.dataset])
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    if a.smoke:
        tr, te = tr[:1500], te[:500]
    X, y, S = d["X"], d["y"], d["static"]
    ytr, yte = y[tr].astype(int), y[te].astype(int)
    Xtr, Xte = eval_pyr.nan_pool(X[tr], 2048), eval_pyr.nan_pool(X[te], 2048)  # no-op here (L < 2048)
    C, L = Xtr.shape[1:]
    dev = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "6"))

    t0 = time.perf_counter()
    Gtr, Gte = IntervalGPU(Xtr, device=dev), IntervalGPU(Xte, device=dev)
    ours = []
    for i in range(a.members):
        q = sample_questions(C, L, 256, np.random.default_rng(i), len(STATS))
        ours.append((np.hstack([Gtr.features(q), S[tr]]).astype(np.float32),
                     np.hstack([Gte.features(q), S[te]]).astype(np.float32)))
    del Gtr, Gte
    k = Rocket(n_kernels=1000, random_state=0).fit(np.zeros_like(Xtr[:1], np.float64)).kernels
    Rtr, Rte = RocketGPU(Xtr, device=dev, masked=True), RocketGPU(Xte, device=dev, masked=True)
    rocket = (np.hstack([Rtr.transform(k), S[tr]]).astype(np.float32),
              np.hstack([Rte.transform(k), S[te]]).astype(np.float32))
    del Rtr, Rte
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"features {time.perf_counter() - t0:.0f}s: ours {ours[0][0].shape}, rocket {rocket[0].shape}, "
          f"rocket NaN {np.isnan(rocket[0]).mean():.4f}", flush=True)
    ns = S.shape[1]
    tables = {"ours": ours, "rocket": [rocket],
              "both": [(np.hstack([rocket[0][:, :-ns or None], f[0]]), np.hstack([rocket[1][:, :-ns or None], f[1]]))
                       for f in ours]}  # static once (from ours)

    def tabpfn(Ftr, Fte, i, tab):
        clf = (eval_pyr.tabpfn(i, all_features=True, n_estimators=1) if tab == "ours"
               else eval_pyr.tabpfn(0))  # rocket: RocketPFN reference (TabPFN default, seed 0)
        return eval_pyr.predict_proba(clf.fit(Ftr, ytr), Fte)[:, 1]

    def xgboost(Ftr, Fte, i, tab):
        return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                 n_jobs=ncpu, random_state=i).fit(Ftr, ytr).predict_proba(Fte)[:, 1]

    def filled(Ftr, Fte):
        Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
        return np.hstack([Ztr, Mtr]), np.hstack([Zte, Mte])

    def logreg(Ftr, Fte, i, tab):
        Btr, Bte = filled(Ftr, Fte)
        return LogisticRegression(C=1.0, max_iter=5000).fit(Btr, ytr).predict_proba(Bte)[:, 1]

    def ridge(Ftr, Fte, i, tab):
        Btr, Bte = filled(Ftr, Fte)
        return RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(Btr, ytr).decision_function(Bte)

    plan = {"tabpfn3": ["ours", "rocket"], "xgboost": ["ours", "rocket", "both"],
            "logreg": ["ours", "rocket", "both"], "ridge": ["ours", "rocket", "both"]}
    fns = {"tabpfn3": tabpfn, "xgboost": xgboost, "logreg": logreg, "ridge": ridge}
    if a.smoke:
        plan.pop("tabpfn3")

    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for m, tabs in plan.items():
        for tab in tabs:
            s = time.perf_counter()
            sc = 0.0
            for i, (Ftr, Fte) in enumerate(tables[tab]):
                sc = sc + fns[m](Ftr, Fte, i, tab)
            sc = sc / len(tables[tab])
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
                       split=a.split, model=m, table=tab, auroc=roc_auc_score(yte, sc),
                       auprc=average_precision_score(yte, sc), n_members=len(tables[tab]),
                       n_cols=tables[tab][0][0].shape[1], n_train=len(tr), n_test=len(te),
                       model_time=round(time.perf_counter() - s, 1), gpu=gpu, host=socket.gethostname())
            rows.append(row)
            print(f"{a.dataset} s{a.split} {m:8s} {tab:7s} AUROC {row['auroc']:.4f} AUPRC {row['auprc']:.4f} "
                  f"({row['model_time']}s)", flush=True)
    if a.smoke:
        print("[smoke] not written")
        return 0
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[ok] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
