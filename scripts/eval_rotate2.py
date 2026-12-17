"""Rotation test, take 2: TabPFN-3's default preset (used by ours: 1 estimator = preset 0 =
squashing scaler + 'svd_quarter_components') appends SVD components, which are the same before and
after a rotation. So:

  (1) main, TabPFN fully DEFAULT: non-linear mix of the value columns, which no SVD can undo
        nl_a = asinh(3 * Z @ Q1_a) @ Q2_a   (Q1, Q2 independent random rotations, a = 0.5 or 1)
      a bijection: no information lost (undo: Q2^T, sinh(.)/3, Q1^T)
  (2) check, TabPFN with the SVD step OFF (global_transformer_name=None) on all its tables

Tables per member (ours 256-8-1 questions + static, as eval_rotate.py):
  A       original, NaN kept
  B       z-score (train stats), NaN -> 0, + 0/1 missing flags (flags never mixed)
  rot_a   B with values Z @ Q1_a (linear rotation, as eval_rotate.py)
  nl_a    B with values non-linearly mixed (above)
Models: tabpfn3 (default) on A, B, rot1, nl0.5, nl1; tabpfn3_nosvd on A, B, rot0.5, rot1, nl1;
xgboost on A, B, rot1, nl0.5, nl1; logreg on B, rot1, nl0.5, nl1. 8 members averaged.
-> results/rotate2_raindrop.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_rotate import NPZ, prep_b, rotation_path  # noqa: E402

OUT = ROOT / "results" / "rotate2_raindrop.csv"
PLAN = {"tabpfn3": ["A", "B", "rot1", "nl0.5", "nl1"],
        "tabpfn3_nosvd": ["A", "B", "rot0.5", "rot1", "nl1"],
        "xgboost": ["A", "B", "rot1", "nl0.5", "nl1"],
        "logreg": ["B", "rot1", "nl0.5", "nl1"]}


def no_svd(clf):
    ic = dict(clf.inference_config)
    ic["PREPROCESS_TRANSFORMS"] = [dataclasses.replace(c, global_transformer_name=None)
                                   for c in ic["PREPROCESS_TRANSFORMS"]]
    return clf.set_params(inference_config=ic)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="CPU: XGBoost / LogReg only, nothing written")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from tsfm.model.intervals import STATS, sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU

    d = np.load(NPZ[a.dataset])
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ytr, yte = y[tr].astype(int), y[te].astype(int)
    C, L = X.shape[1:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Gtr, Gte = IntervalGPU(X[tr], device=dev), IntervalGPU(X[te], device=dev)
    qs = [sample_questions(C, L, a.k, np.random.default_rng(i), len(STATS)) for i in range(a.members)]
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
            return eval_pyr.predict_proba(clf.fit(Ftr, ytr), Fte)[:, 1]
        return f

    def xgboost(Ftr, Fte, i):
        return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                 n_jobs=6, random_state=i).fit(Ftr, ytr).predict_proba(Fte)[:, 1]

    def logreg(Ftr, Fte, i):
        return LogisticRegression(C=1.0, max_iter=5000).fit(Ftr, ytr).predict_proba(Fte)[:, 1]

    models = {"tabpfn3": tabpfn(True), "tabpfn3_nosvd": tabpfn(False), "xgboost": xgboost, "logreg": logreg}
    if a.smoke:
        models = {m: models[m] for m in ("xgboost", "logreg")}

    proba, tm = {}, {}
    for i, (Ftr, Fte) in enumerate(pre):
        t0 = time.perf_counter()
        Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
        r1, r2 = rotation_path(Ztr.shape[1], 10_000 + i), rotation_path(Ztr.shape[1], 50_000 + i)

        def table(name):
            if name == "A":
                return Ftr, Fte
            if name == "B":
                vtr, vte = Ztr, Zte
            elif name.startswith("rot"):
                Q = r1(float(name[3:]))
                vtr, vte = Ztr @ Q, Zte @ Q
            else:
                al = float(name[2:])
                Q1, Q2 = r1(al), r2(al)
                vtr, vte = np.arcsinh(3 * (Ztr @ Q1)) @ Q2, np.arcsinh(3 * (Zte @ Q1)) @ Q2
            return (np.hstack([vtr, Mtr]).astype(np.float32), np.hstack([vte, Mte]).astype(np.float32))

        cache = {}
        for m, f in models.items():
            for t in PLAN[m]:
                if t not in cache:
                    cache[t] = table(t)
                s = time.perf_counter()
                proba[(t, m)] = proba.get((t, m), 0) + f(*cache[t], i)
                tm[(t, m)] = tm.get((t, m), 0) + time.perf_counter() - s
        print(f"member {i}: {Ztr.shape[1]} values + {Mtr.shape[1]} flags, {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for (t, m), pr in proba.items():
        pr = pr / a.members
        rows.append(dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
                         split=a.split, model=m, table=t, auroc=roc_auc_score(yte, pr),
                         auprc=average_precision_score(yte, pr), n_train=len(tr), n_test=len(te),
                         model_time=round(tm[(t, m)], 1), gpu=gpu, host=socket.gethostname()))
        print(f"{a.dataset} s{a.split} {t:6s} {m:14s} AUROC {rows[-1]['auroc']:.4f} AUPRC {rows[-1]['auprc']:.4f}",
              flush=True)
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
