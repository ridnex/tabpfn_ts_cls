"""Does TabPFN-3's synthetic (DAG) prior matter for our 256-8-1 table? Three tests, same table as
eval_rotate.py / eval_pyr.run_interval (8 members x 256 questions + static, seed 0):

    python scripts/eval_prior.py --exp small  --dataset P12 --split 1
    python scripts/eval_prior.py --exp links  --dataset P12 --split 1
    python scripts/eval_prior.py --exp tabicl --dataset P12 --split 1

small   train on a stratified random share of the train patients (5/10/25/50%, 3 draws each; 100% once),
        test unchanged. TabPFN-3 vs XGBoost on the original table (NaN kept).
links   break the links between columns in the TRAIN table only (test real): values are permuted among
        train patients with the SAME label, so every column keeps its own label information.
          L0 = no shuffle
          L1 = whole sensor blocks move together (all questions on one sensor; static = one block):
               links within a sensor kept, links between sensors broken
          L2 = every column on its own: all links broken
        One shuffle per member (seed 20_000 + member). TabPFN-3 + XGBoost on the NaN table,
        LogReg on the filled + flags version of the same shuffled table.
tabicl  TabICL v2 (synthetic SCM prior, other team) vs TabPFN-3 on the same tables:
          A = original (NaN; TabICL mean-imputes internally), B = z-score + fill + missing flags.
        TabICL with 1 estimator per member (= ours) and with its default 8.
Probabilities averaged over the 8 members. -> results/prior_raindrop.csv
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

NPZ = {**NPZ, "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz", "MIMIC3": ROOT / "data/mimic3/mimic3_ihm.npz",
       "EICU": ROOT / "data/eicu/eicu_ihm.npz"}
OUT = ROOT / "results" / "prior_raindrop.csv"
OUT_MC = ROOT / "results" / "prior_pam.csv"  # multiclass (PAM): accuracy / macro P, R, F1


from subsets import stratified_subset  # noqa: E402  (shared with eval_sample.py / mtm_sample.py)


def shuffle_within_class(F, y, blocks, rng):
    """Permute rows of each column block among rows with the same label."""
    G = F.copy()
    for J in blocks:
        for c in np.unique(y):
            r = np.flatnonzero(y == c)
            G[np.ix_(r, J)] = F[np.ix_(rng.permutation(r), J)]
    return G


LINKS2 = ["L0", "both_L1", "both_L2", "dose0.1", "dose0.25", "dose0.5", "dose0.75", "dose1",
          "time_blocks", "stat_blocks", "values_only", "nocount_L0", "nocount_L2", "len_L0", "len_L2"]


def shuffle_values_only(F, y, rng, count_cols):
    """Within class, permute only the OBSERVED values of each column among the rows that observed it:
    every row keeps its own missing pattern (NaN; count 0 for count columns), values come from others."""
    G = F.copy()
    for j in range(F.shape[1]):
        for c in np.unique(y):
            r = np.flatnonzero(y == c)
            r = r[(F[r, j] > 0) if j in count_cols else np.isfinite(F[r, j])]
            G[r, j] = F[rng.permutation(r), j]
    return G


def links2_cond(lv, qs, ytr, yte, k, ns, L, rec_len):
    """Train-only within-class shuffles unless noted (seed 20_000 + member, as in --exp links).
    both_L1/L2  train AND test shuffled within class (test seed 40_000 + member): no train/test mismatch
    dose<p>     share p of all columns (random, nested in p; seed 30_000 + member) shuffled one by one
    time_blocks questions grouped by window-centre quarter of the record (across sensors/stats), static 1 block
    stat_blocks questions grouped by statistic (all means together, all counts together, ...), static 1 block
    values_only every row keeps its own missing pattern, observed values shuffled within class
    nocount_*   count questions removed (train and test); L0 = no shuffle, L2 = every column alone
    len_*       + record length column (never shuffled); L0 / L2 as above"""
    from tsfm.model.intervals import STATS
    ic = STATS.index("count")

    def f(F, Ft, i):
        q = qs[i]
        rng = np.random.default_rng(20_000 + i)
        d = F.shape[1]
        static = k + np.arange(ns)
        single = [np.array([j]) for j in range(d)]
        if lv == "L0":
            return F, ytr, Ft
        if lv.startswith("both_"):
            sens = q[0]
            blocks = single if lv.endswith("L2") else \
                [np.flatnonzero(sens == c) for c in np.unique(sens)] + [static]
            return (shuffle_within_class(F, ytr, blocks, rng), ytr,
                    shuffle_within_class(Ft, yte, blocks, np.random.default_rng(40_000 + i)))
        if lv.startswith("dose"):
            p = float(lv[4:])
            cols = np.random.default_rng(30_000 + i).permutation(d)[:round(p * d)]
            return shuffle_within_class(F, ytr, [np.array([j]) for j in cols], rng), ytr, Ft
        if lv == "time_blocks":
            b = np.minimum(((q[1] + q[2]) / 2 * 4 / L).astype(int), 3)
            return shuffle_within_class(F, ytr, [np.flatnonzero(b == v) for v in np.unique(b)] + [static],
                                        rng), ytr, Ft
        if lv == "stat_blocks":
            return shuffle_within_class(F, ytr, [np.flatnonzero(q[3] == v) for v in np.unique(q[3])] + [static],
                                        rng), ytr, Ft
        if lv == "values_only":
            return shuffle_values_only(F, ytr, rng, set(np.flatnonzero(q[3] == ic).tolist())), ytr, Ft
        if lv.startswith("nocount_"):
            keep = np.concatenate([np.flatnonzero(q[3] != ic), static])
            F, Ft = F[:, keep], Ft[:, keep]
            if lv.endswith("L2"):
                F = shuffle_within_class(F, ytr, [np.array([j]) for j in range(F.shape[1])], rng)
            return F, ytr, Ft
        if lv.startswith("len_"):
            if lv.endswith("L2"):
                F = shuffle_within_class(F, ytr, single, rng)
            return np.hstack([F, rec_len[0][:, None]]), ytr, np.hstack([Ft, rec_len[1][:, None]])
        raise ValueError(lv)
    return f


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["small", "links", "links2", "tabicl"], required=True)
    p.add_argument("--levels", default=",".join(LINKS2))
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--fracs", default="0.05,0.1,0.25,0.5,1")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--models", default="", help="comma list to keep (e.g. tabpfn3); empty = all")
    p.add_argument("--smoke", action="store_true", help="CPU: no TabPFN / TabICL, nothing written")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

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
    ns = S.shape[1]
    with np.errstate(all="ignore"):  # record length = last observed slot (any sensor) + 1
        obs = np.isfinite(X).any(1)
        rec_len = np.where(obs.any(1), L - np.argmax(obs[:, ::-1], 1), 0).astype(np.float32)
    rec_len = (rec_len[tr], rec_len[te])

    def tabpfn(Ftr, yt, Fte, i):
        clf = eval_pyr.tabpfn(i, all_features=True, n_estimators=1).fit(Ftr, yt)  # = ours 256-8-1
        return eval_pyr.predict_proba(clf, Fte)

    def xgboost(Ftr, yt, Fte, i):
        return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                 n_jobs=6, random_state=i).fit(Ftr, yt).predict_proba(Fte)

    def logreg(Ftr, yt, Fte, i):
        Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
        return LogisticRegression(C=1.0, max_iter=5000).fit(np.hstack([Ztr, Mtr]), yt).predict_proba(
            np.hstack([Zte, Mte]))

    def tabicl(n_est):
        def f(Ftr, yt, Fte, i):
            from tabicl import TabICLClassifier
            clf = TabICLClassifier(n_estimators=n_est, device=dev, random_state=i, allow_auto_download=False)
            return clf.fit(Ftr, yt).predict_proba(Fte)
        return f

    def b_table(f):  # model on the filled + flags table
        def g(Ftr, yt, Fte, i):
            Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
            return f(np.hstack([Ztr, Mtr]).astype(np.float32), yt, np.hstack([Zte, Mte]).astype(np.float32), i)
        return g

    # jobs: list of (condition dict, model name, fn, train-row selector / transform per member)
    if a.exp == "small":
        models = {"xgboost": xgboost} if a.smoke else {"tabpfn3": tabpfn, "xgboost": xgboost}
        conds = []
        for fr in [float(x) for x in a.fracs.split(",")]:
            for dr in range(1 if fr >= 1 else a.draws):
                rows = np.arange(len(ytr)) if fr >= 1 else stratified_subset(
                    ytr, fr, np.random.default_rng(1000 * a.split + 10 * dr + round(100 * fr)))
                conds.append((dict(frac=fr, draw=dr, n_ctx=len(rows), pos_ctx=int(ytr[rows].sum())),
                              lambda F, Ft, i, rows=rows: (F[rows], ytr[rows], Ft)))
    elif a.exp == "links":
        models = {"xgboost": xgboost, "logreg": logreg} if a.smoke else \
            {"tabpfn3": tabpfn, "xgboost": xgboost, "logreg": logreg}
        conds = []
        for lv in ("L0", "L1", "L2"):
            def tf(F, Ft, i, lv=lv):
                if lv == "L0":
                    return F, ytr, Ft
                if lv == "L1":
                    sens = qs[i][0]
                    blocks = [np.flatnonzero(sens == c) for c in np.unique(sens)] + [a.k + np.arange(ns)]
                else:
                    blocks = [np.array([j]) for j in range(F.shape[1])]
                return shuffle_within_class(F, ytr, blocks, np.random.default_rng(20_000 + i)), ytr, Ft
            conds.append((dict(level=lv), tf))
    elif a.exp == "links2":
        models = {"xgboost": xgboost, "logreg": logreg} if a.smoke else \
            {"tabpfn3": tabpfn, "xgboost": xgboost, "logreg": logreg}
        conds = [(dict(level=lv), links2_cond(lv, qs, ytr, yte, a.k, ns, L, rec_len))
                 for lv in a.levels.split(",")]
    else:
        models = {"xgboost": xgboost} if a.smoke else {
            "tabpfn3": tabpfn, "tabicl_e1": tabicl(1), "tabicl_e8": tabicl(8)}
        models = {**{f"{m}_A": f for m, f in models.items()}, **{f"{m}_B": b_table(f) for m, f in models.items()}}
        conds = [(dict(), lambda F, Ft, i: (F, ytr, Ft))]

    if a.models:
        models = {m: f for m, f in models.items() if m in a.models.split(",")}
    proba, tm = {}, {}
    for i, (Ftr, Fte) in enumerate(pre):
        t0 = time.perf_counter()
        for ci, (meta, sel) in enumerate(conds):
            Fc, yc, Ftc = sel(Ftr, Fte, i)
            for m, f in models.items():
                t = time.perf_counter()
                proba[(ci, m)] = proba.get((ci, m), 0) + f(Fc, yc, Ftc, i)
                tm[(ci, m)] = tm.get((ci, m), 0) + time.perf_counter() - t
        print(f"member {i}: {len(conds)} conditions x {len(models)} models, {time.perf_counter() - t0:.0f}s",
              flush=True)

    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for (ci, m), pr in proba.items():
        pr = pr / a.members
        meta = conds[ci][0]
        rows.append(dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), exp=a.exp,
                         dataset=a.dataset, split=a.split, model=m, frac=meta.get("frac", ""),
                         draw=meta.get("draw", ""), n_ctx=meta.get("n_ctx", len(ytr)),
                         pos_ctx=meta.get("pos_ctx", int(ytr.sum())), level=meta.get("level", ""),
                         **(dict(auroc=roc_auc_score(yte, pr[:, 1]), auprc=average_precision_score(yte, pr[:, 1]))
                            if pr.shape[1] == 2 else
                            dict(auroc="", auprc="", accuracy=accuracy_score(yte, pr.argmax(1)),
                                 precision=precision_score(yte, pr.argmax(1), average="macro", zero_division=0),
                                 recall=recall_score(yte, pr.argmax(1), average="macro"),
                                 f1=f1_score(yte, pr.argmax(1), average="macro"))),
                         n_test=len(te), model_time=round(tm[(ci, m)], 1), gpu=gpu, host=socket.gethostname()))
        r = rows[-1]
        print(f"{a.exp} {a.dataset} s{a.split} {m:12s} frac {r['frac']!s:5s} draw {r['draw']!s:2s} "
              f"level {r['level']:3s} n_ctx {r['n_ctx']:6d} " + (f"AUROC {r['auroc']:.4f} AUPRC {r['auprc']:.4f}" if r['auroc'] != ""
              else f"acc {r['accuracy']:.4f} F1 {r['f1']:.4f}"), flush=True)
    if a.smoke:
        print("[smoke] not written")
        return 0
    out = OUT if "accuracy" not in rows[0] else OUT_MC
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[ok] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
