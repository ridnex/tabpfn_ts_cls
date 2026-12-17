"""Exp 3, "paired TabITS": turn single-column signals into PAIR signals without losing information.

    python scripts/eval_paired.py --dataset P12 --split 1

Ours 256-8-1 table (8 members x 256 questions + static, seed 0, as eval_pyr.run_interval). Each query
column r is standardised with train mean / std (NaN kept). For a random share p of the 256 query
columns (seed 60_000 + member, nested in p) and noise z ~ N(0, 1) per row and column (seed 70_000 + member,
the same draw for every variant):
  paired_s<sig>_p<p>  r -> two columns (r + sig*z) and sig*z: each alone says little, together give r
                      exactly (r = col1 - col2); NaN cells: col1 NaN, col2 a number
  width_s<sig>_p<p>   r unchanged + extra column sig*z: same width and noise, no pairing (width control)
  noise_s1_p<p>       r replaced by z: real information loss (reference)
  base                no change
TabPFN-3 (default, = ours) and XGBoost on the NaN tables; TabPFN-3 with its SVD step off on base and
paired p=1; LogReg on the filled + flags version (z-score, NaN -> 0, 0/1 flags) of the same variants,
built from the filled r so col1 - col2 = r there too (information control: a linear model can take
col1 - col2, so it should stay flat). Static columns are never changed.
Binary (P12, P19): AUROC / AUPRC; PAM (8 classes): accuracy / macro F1. -> results/paired_raindrop.csv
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
from eval_rotate import NPZ, prep_b  # noqa: E402
from eval_rotate2 import no_svd  # noqa: E402

NPZ = {**NPZ, "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz"}
OUT = ROOT / "results" / "paired_raindrop.csv"
VARIANTS = (["base"] + [f"paired_s1_p{p}" for p in ("0.25", "0.5", "1")]
            + [f"width_s1_p{p}" for p in ("0.25", "0.5", "1")]
            + [f"noise_s1_p{p}" for p in ("0.25", "0.5", "1")]
            + [f"paired_s3_p{p}" for p in ("0.25", "0.5", "1")] + ["width_s3_p1"])
NOSVD = ["base", "paired_s1_p1", "paired_s3_p1"]


def variant(M, name, k, Zn, perm):
    """M (n, k + static) with query columns standardised; Zn (n, k) N(0,1) noise."""
    if name == "base":
        return M
    kind, s, p = name.split("_")
    sig, sel = float(s[1:]), perm[:round(float(p[1:]) * k)]
    z = sig * Zn[:, sel]
    if kind == "paired":
        out = M.copy()
        out[:, sel] = M[:, sel] + z  # NaN stays NaN
        return np.hstack([out, z])
    if kind == "width":
        return np.hstack([M, z])
    out = M.copy()
    out[:, sel] = Zn[:, sel]  # noise
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="CPU: XGBoost / LogReg only, nothing written")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

    import eval_pyr
    from tsfm.model.intervals import STATS, sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU

    d = np.load(NPZ[a.dataset])
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ytr, yte = y[tr].astype(int), y[te].astype(int)
    C, L = X.shape[1:]
    k = a.k
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Gtr, Gte = IntervalGPU(X[tr], device=dev), IntervalGPU(X[te], device=dev)
    qs = [sample_questions(C, L, k, np.random.default_rng(i), len(STATS)) for i in range(a.members)]
    pre = [(np.hstack([Gtr.features(q), S[tr]]).astype(np.float32),
            np.hstack([Gte.features(q), S[te]]).astype(np.float32)) for q in qs]
    del Gtr, Gte
    if dev == "cuda":
        torch.cuda.empty_cache()

    def tabpfn(svd):
        def f(Ftr, Fte, i):
            clf = eval_pyr.tabpfn(i, all_features=True, n_estimators=1)  # = ours 256-8-1
            if not svd:
                clf = no_svd(clf)
            return eval_pyr.predict_proba(clf.fit(Ftr, ytr), Fte)
        return f

    def xgboost(Ftr, Fte, i):
        return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                 n_jobs=6, random_state=i).fit(Ftr, ytr).predict_proba(Fte)

    def logreg(Ftr, Fte, i):
        return LogisticRegression(C=1.0, max_iter=5000).fit(Ftr, ytr).predict_proba(Fte)

    plan = {"tabpfn3": (tabpfn(True), "nan", VARIANTS), "tabpfn3_nosvd": (tabpfn(False), "nan", NOSVD),
            "xgboost": (xgboost, "nan", VARIANTS), "logreg": (logreg, "filled", VARIANTS)}
    if a.smoke:
        plan = {m: plan[m] for m in ("xgboost", "logreg")}

    proba, tm = {}, {}
    for i, (Ftr, Fte) in enumerate(pre):
        t0 = time.perf_counter()
        with np.errstate(all="ignore"):
            mu, sd = np.nanmean(Ftr[:, :k], 0), np.nanstd(Ftr[:, :k], 0)
        mu = np.where(np.isnan(mu), 0, mu)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1, sd)
        Ntr = np.hstack([(Ftr[:, :k] - mu) / sd, Ftr[:, k:]]).astype(np.float32)  # NaN kept
        Nte = np.hstack([(Fte[:, :k] - mu) / sd, Fte[:, k:]]).astype(np.float32)
        Btr, Bte, Mtr, Mte = prep_b(Ftr, Fte)  # filled values (query cols identical scaling) + flags
        r = np.random.default_rng(70_000 + i)
        Ztr, Zte = r.normal(size=(len(Ftr), k)), r.normal(size=(len(Fte), k))
        perm = np.random.default_rng(60_000 + i).permutation(k)
        for m, (f, kind, vs) in plan.items():
            for v in vs:
                if kind == "nan":
                    T = (variant(Ntr, v, k, Ztr, perm), variant(Nte, v, k, Zte, perm))
                else:
                    T = (np.hstack([variant(Btr, v, k, Ztr, perm), Mtr]), np.hstack([variant(Bte, v, k, Zte, perm), Mte]))
                T = tuple(t.astype(np.float32) for t in T)
                s = time.perf_counter()
                proba[(v, m)] = proba.get((v, m), 0) + f(*T, i)
                tm[(v, m)] = tm.get((v, m), 0) + time.perf_counter() - s
        print(f"member {i}: {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for (v, m), pr in proba.items():
        pr = pr / a.members
        pred = pr.argmax(1)
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
                   split=a.split, model=m, variant=v, auroc="", auprc="",
                   accuracy=accuracy_score(yte, pred), f1=f1_score(yte, pred, average="macro"),
                   n_train=len(tr), n_test=len(te), model_time=round(tm[(v, m)], 1), gpu=gpu,
                   host=socket.gethostname())
        if pr.shape[1] == 2:
            row.update(auroc=roc_auc_score(yte, pr[:, 1]), auprc=average_precision_score(yte, pr[:, 1]))
        rows.append(row)
        main_m = ("auroc", "auprc") if pr.shape[1] == 2 else ("accuracy", "f1")
        print(f"{a.dataset} s{a.split} {v:14s} {m:14s} " + " ".join(f"{x} {row[x]:.4f}" for x in main_m), flush=True)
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
