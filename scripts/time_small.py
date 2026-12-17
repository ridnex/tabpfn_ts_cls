"""End-to-end time of ours 256-8-1 (and XGBoost on the same table) on a share of the train patients.

    python scripts/time_small.py --dataset P12 --frac 0.05 --model tabpfn3

One fresh process per run (cold: CUDA init and TabPFN checkpoint load included). Same subset as
eval_prior.py --exp small, draw 0. Stages (GPU synchronised):
  import  python imports (torch, tabpfn, ...)
  load    read the npz + pick the train subset
  feat    GPU features of all 8 members (256 questions + static)
  model   8 x (fit + predict) of TabPFN-3 (all features, 1 estimator) or XGBoost (100 trees, CPU hist)
  e2e     load + feat + model (= what one user call costs after Python is up)
  wall    everything, imports included
-> results/small_time.csv
"""
from __future__ import annotations

import time

T0 = time.perf_counter()
import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "small_time.csv"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--frac", type=float, required=True)
    p.add_argument("--model", choices=["tabpfn3", "xgboost"], default="tabpfn3")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--rep", type=int, default=0)
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from eval_prior import stratified_subset
    from eval_rotate import NPZ
    from tsfm.model.intervals import STATS, sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU
    if a.model == "tabpfn3":
        import tabpfn  # noqa: F401
    torch.cuda.init()
    t_import = time.perf_counter() - T0

    t = time.perf_counter()
    d = np.load(NPZ[a.dataset])
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ytr_all = y[tr].astype(int)
    rows = np.arange(len(tr)) if a.frac >= 1 else stratified_subset(
        ytr_all, a.frac, np.random.default_rng(1000 * a.split + round(100 * a.frac)))  # = eval_prior draw 0
    tr = tr[rows]
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr].astype(int), y[te].astype(int)
    Str, Ste = S[tr], S[te]
    t_load = time.perf_counter() - t

    t = time.perf_counter()
    C, L = Xtr.shape[1:]
    Gtr, Gte = IntervalGPU(Xtr), IntervalGPU(Xte)
    pre = []
    for i in range(8):
        q = sample_questions(C, L, 256, np.random.default_rng(i), len(STATS))
        pre.append((np.hstack([Gtr.features(q), Str]).astype(np.float32),
                    np.hstack([Gte.features(q), Ste]).astype(np.float32)))
    torch.cuda.synchronize()
    del Gtr, Gte
    torch.cuda.empty_cache()
    t_feat = time.perf_counter() - t

    t = time.perf_counter()
    proba = 0
    for i, (Ftr, Fte) in enumerate(pre):
        if a.model == "tabpfn3":
            clf = eval_pyr.tabpfn(i, all_features=True, n_estimators=1).fit(Ftr, ytr)
            proba = proba + eval_pyr.predict_proba(clf, Fte)[:, 1]
        else:
            m = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                  n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), random_state=i)
            proba = proba + m.fit(Ftr, ytr).predict_proba(Fte)[:, 1]
    torch.cuda.synchronize()
    t_model = time.perf_counter() - t
    proba = proba / 8

    row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
               split=a.split, frac=a.frac, rep=a.rep, model=a.model, n_train=len(tr), pos_train=int(ytr.sum()),
               n_test=len(te), auroc=roc_auc_score(yte, proba), auprc=average_precision_score(yte, proba),
               t_import=round(t_import, 2), t_load=round(t_load, 2), t_feat=round(t_feat, 2),
               t_model=round(t_model, 2), t_e2e=round(t_load + t_feat + t_model, 2),
               t_wall=round(time.perf_counter() - T0, 2), gpu=torch.cuda.get_device_name(0),
               cpus=os.environ.get("SLURM_CPUS_PER_TASK", ""), host=socket.gethostname())
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(" ".join(f"{k}={v}" for k, v in row.items() if k not in ("timestamp", "host")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
