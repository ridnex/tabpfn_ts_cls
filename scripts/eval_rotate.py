"""Prior-mismatch test: same information, broken column structure (random rotation of the table).

    python scripts/eval_rotate.py --dataset P12 --split 1

Ours 256-8-1 table (8 members x 256 random questions + static, exactly as eval_pyr.run_interval,
seed 0), then per member:
  A        original table, NaN kept                         -> TabPFN-3, XGBoost
  B (a=0)  z-score (train mean/std), NaN -> 0 (= train mean),
           + one 0/1 "was missing" flag per column with any NaN -> TabPFN-3, XGBoost, LogReg
  C (a>0)  B with the VALUE part rotated: Z @ Q_a, Q_a = expm(a * logm(Q)), Q = random (Haar)
           rotation, one per member (seed = member), same for train and test; flags NOT rotated.
           a = 1: full random rotation; a in (0, 1): part of the way. Q_a is a rotation for every a,
           so no information is lost (rotate back with Q_a^T).
LogReg (L2) is rotation-invariant -> must stay flat (control + code check).
Probabilities averaged over the 8 members for every model. -> results/rotate_raindrop.csv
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "rotate_raindrop.csv"
NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz", "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz"}


def rotation_path(d: int, seed: int):
    """Random Haar rotation Q (det +1) and its real log: Q_a = expm(a * Lg)."""
    from scipy.linalg import expm, logm, qr
    r = np.random.default_rng(seed)
    q, rr = qr(r.normal(size=(d, d)))
    q = q * np.sign(np.diag(rr))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    lg = np.real(logm(q))
    lg = (lg - lg.T) / 2  # exact skew-symmetric -> expm gives an exact rotation
    return lambda a: expm(a * lg)


def prep_b(Ftr, Fte):
    """z-score with train stats, NaN -> 0, + missing flags (columns with any NaN in train or test)."""
    mu = np.nanmean(Ftr, 0)
    sd = np.nanstd(Ftr, 0)
    mu = np.where(np.isnan(mu), 0, mu)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1, sd)
    Ztr, Zte = np.nan_to_num((Ftr - mu) / sd), np.nan_to_num((Fte - mu) / sd)
    fl = np.isnan(Ftr).any(0) | np.isnan(Fte).any(0)
    return Ztr, Zte, np.isnan(Ftr[:, fl]).astype(np.float32), np.isnan(Fte[:, fl]).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    p.add_argument("--no-tabpfn", action="store_true", help="CPU smoke test: controls only")
    a = p.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]

    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from tsfm.model.intervals import STATS, sample_questions

    d = np.load(NPZ[a.dataset])
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ytr, yte = y[tr].astype(int), y[te].astype(int)
    Xtr, Xte = eval_pyr.nan_pool(X[tr], 2048), eval_pyr.nan_pool(X[te], 2048)  # = run_interval (no-op here)
    C, L = Xtr.shape[1:]
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tsfm.model.intervals_gpu import IntervalGPU
    Gtr, Gte = IntervalGPU(Xtr, device=dev), IntervalGPU(Xte, device=dev)
    qs = [sample_questions(C, L, a.k, np.random.default_rng(i), len(STATS)) for i in range(a.members)]
    pre = [(np.hstack([Gtr.features(q), S[tr]]).astype(np.float32),
            np.hstack([Gte.features(q), S[te]]).astype(np.float32)) for q in qs]
    del Gtr, Gte
    if dev == "cuda":
        torch.cuda.empty_cache()

    conds = ["A"] + [f"a{al:g}" for al in alphas]
    proba = {}  # (cond, model) -> summed test proba of class 1
    t_model = {}

    def add(cond, model, pr, t):
        proba[(cond, model)] = proba.get((cond, model), 0) + pr
        t_model[(cond, model)] = t_model.get((cond, model), 0) + t

    def fit_tabpfn(Ftr_, Fte_, i):
        clf = eval_pyr.tabpfn(i, all_features=True, n_estimators=1).fit(Ftr_, ytr)  # = ours 256-8-1
        return eval_pyr.predict_proba(clf, Fte_)[:, 1]

    def fit_xgb(Ftr_, Fte_, i):
        m = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                              n_jobs=6, random_state=i).fit(Ftr_, ytr)
        return m.predict_proba(Fte_)[:, 1]

    def fit_lr(Ftr_, Fte_, i):
        m = LogisticRegression(C=1.0, max_iter=5000, tol=1e-6).fit(Ftr_, ytr)
        return m.predict_proba(Fte_)[:, 1]

    models = {"xgboost": fit_xgb, "logreg": fit_lr}
    if not a.no_tabpfn:
        models = {"tabpfn3": fit_tabpfn, **models}
    for i, (Ftr, Fte) in enumerate(pre):
        t0 = time.perf_counter()
        for m in ("tabpfn3", "xgboost"):
            if m in models:
                t = time.perf_counter()
                add("A", m, models[m](Ftr, Fte, i), time.perf_counter() - t)
        Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
        rot = rotation_path(Ztr.shape[1], 10_000 + i)
        for al, cond in zip(alphas, conds[1:]):
            Q = rot(al).astype(np.float64)
            Rtr = np.hstack([Ztr @ Q, Mtr]).astype(np.float32)
            Rte = np.hstack([Zte @ Q, Mte]).astype(np.float32)
            for m, f in models.items():
                t = time.perf_counter()
                add(cond, m, f(Rtr, Rte, i), time.perf_counter() - t)
        print(f"member {i}: cols A {Ftr.shape[1]} nan {np.isnan(Ftr).mean():.3f}, B/C {Ztr.shape[1]} values + "
              f"{Mtr.shape[1]} flags, {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for (cond, m), pr in proba.items():
        pr = pr / a.members
        rows.append(dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
                         split=a.split, model=m, cond=cond,
                         alpha="" if cond == "A" else cond[1:],
                         table="orig_nan" if cond == "A" else "filled+flags_rot",
                         auroc=roc_auc_score(yte, pr), auprc=average_precision_score(yte, pr),
                         n_train=len(tr), n_test=len(te), model_time=round(t_model[(cond, m)], 1),
                         gpu=gpu, host=socket.gethostname()))
        print(f"{a.dataset} s{a.split} {cond:6s} {m:8s} AUROC {rows[-1]['auroc']:.4f} AUPRC {rows[-1]['auprc']:.4f}",
              flush=True)
    if a.no_tabpfn:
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
