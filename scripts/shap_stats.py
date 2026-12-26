"""Appendix study, Experiment 2: exact Shapley values of the 7 statistics for ours 256-8-1.

Model: ours 256-8-1 as in run_interval (K=256, 8 members, 1 estimator, TabPFN-3, all features, GPU features,
NaN kept, static columns, seed 0): same questions, same tabpfn() call, probabilities averaged over members.

Players = 7 groups, group k = all interval columns of statistic k (static columns are never hidden).
For a test row x and a set S of visible groups, the columns of the hidden groups are replaced, all together,
by the values of one TRAINING row b (not NaN: NaN already means "empty window"); 10 random training rows per
test row (the same 10 for every S and every member), predictions averaged:
    v_S(x) = mean over members m, mean over the 10 rows b of  p_m(x_S, b_rest)
Exact Shapley over all 2^7 = 128 sets. TabPFN-3 is fitted once per member, then all changed rows are predicted
in large batches.

Explained output: P(positive class) on P12 / P19; on PAM the probability of the class predicted from the full
table. From the same predictions also Shapley values of the log loss (-log p_true): negative = the statistic
lowers the loss (helps).
Check: sum of Shapley values = v_full - v_empty (exact by construction; max error reported).

Determinism: TabPFN-3's predict_proba draws from the unseeded global random state on every call (same fitted
model, same rows, two calls: P(death) differs by up to 0.27 on P12). So all global seeds are reset right before
every predict call: each member is then one fixed deterministic model, and a row's prediction is the same alone
or inside any batch (checked: max difference 0). The full-table test metrics are therefore one draw of the
model and can differ from the logged runs by the usual run-to-run noise (up to ~1 AUPRC point).

Writes its own files: results/shap_stats/<ds>.csv (per split x statistic + one check row per split) and
results/shap_stats/<ds>_split<k>.npz (all 128-set predictions, rows, background rows), so other summaries can
be computed later without rerunning.

  python scripts/shap_stats.py --dataset P12
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from math import factorial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
OUT_DIR = ROOT / "results" / "shap_stats"
STATS = ("mean", "std", "min", "max", "last", "slope", "count")
NG = len(STATS)
FIELDS = ["timestamp", "dataset", "split", "row", "stat", "n_cols", "mean_abs_shap", "mean_shap", "mean_loss_shap",
          "mean_abs_loss_shap", "n_rows", "n_bg", "members", "base", "full", "max_additivity_err",
          "test_auroc", "test_auprc", "test_accuracy", "test_f1", "fit_mode", "time_s", "gpu", "host", "notes"]


def shapley(v: np.ndarray) -> np.ndarray:
    """v (..., 128) value of every set (bit k = group k visible) -> (..., 7) exact Shapley values."""
    size = np.array([bin(c).count("1") for c in range(2 ** NG)])
    w = np.array([factorial(s) * factorial(NG - s - 1) / factorial(NG) for s in range(NG)])
    phi = np.zeros(v.shape[:-1] + (NG,))
    for k in range(NG):
        S = np.array([c for c in range(2 ** NG) if not c >> k & 1])
        phi[..., k] = ((v[..., S | 1 << k] - v[..., S]) * w[size[S]]).sum(-1)
    return phi


def member_tables(Xtr, Xte, ea, i):
    """Member i's (Ftr, Fte, stat of each interval column) exactly as run_interval (default stats, GPU)."""
    import eval_pyr
    import torch
    from tsfm.model.intervals import sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU
    C, L = Xtr.shape[1:]
    q = sample_questions(C, L, ea.iv_k, np.random.default_rng(i + 1000 * ea.iv_seed), NG)
    Ftr, Fte = IntervalGPU(Xtr).features(q), IntervalGPU(Xte).features(q)
    torch.cuda.empty_cache()
    Ftr, Fte = eval_pyr.add_static(Ftr, Fte, ea)
    return np.asarray(Ftr, np.float32), np.asarray(Fte, np.float32), np.asarray(q[3])


def fit(Ftr, ytr, ea, i, fit_mode):
    import eval_pyr
    clf = eval_pyr.tabpfn(i, all_features=not ea.iv_tabpfn_default, n_estimators=ea.iv_estimators,
                          autoscale=not ea.iv_no_autoscale)
    clf.fit_mode = fit_mode
    return clf.fit(Ftr, ytr)


def seed_all(seed: int = 0) -> None:
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(clf, X, chunk):
    """predict_proba in chunks, every call from the same global random state (see Determinism above)."""
    out = []
    for i in range(0, len(X), chunk):
        seed_all()
        out.append(clf.predict_proba(X[i:i + chunk]))
    return np.concatenate(out)


def changed_rows(x, B, vis):
    """x (T, P), B (T, nb, P), vis (128, P) -> (T*128*nb, P): visible columns from x, the rest from B."""
    return np.where(vis[None, :, None, :], x[:, None, None, :], B[:, None, :, :]).reshape(-1, x.shape[1])


def run_split(ds, split, a, ea, gpu, host, out_dir):
    import eval_pyr
    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
    from stat_choice import load
    t_start = time.perf_counter()
    Xtr, ytr, Xte, yte, static = load(ds, split)
    ea.static = static
    Xtr, Xte = eval_pyr.nan_pool(Xtr, ea.rocket_max_len), eval_pyr.nan_pool(Xte, ea.rocket_max_len)
    n_te = len(yte)
    sel = np.sort(np.random.default_rng(a.seed + split).choice(n_te, min(a.n_test, n_te), replace=False))
    rb = np.random.default_rng(a.seed + 100 + split)
    bg = np.stack([rb.choice(len(ytr), a.n_bg, replace=False) for _ in sel])          # (T, nb) train rows
    T = len(sel)
    combos = np.arange(2 ** NG)
    V, full_test, ncols = None, 0.0, np.zeros((a.members, NG), int)
    for i in range(a.members):
        t0 = time.perf_counter()
        Ftr, Fte, st = member_tables(Xtr, Xte, ea, i)
        ncols[i] = np.bincount(st, minlength=NG)
        P = Ftr.shape[1]
        stat_col = np.full(P, -1)
        stat_col[:len(st)] = st                                                       # static columns: -1
        vis = np.ones((2 ** NG, P), bool)                                             # static: always visible
        for k in range(NG):
            vis[:, stat_col == k] = (combos >> k & 1).astype(bool)[:, None]
        clf = fit(Ftr, ytr, ea, i, a.fit_mode)
        full_test = full_test + predict(clf, Fte, a.batch_rows)                        # whole test set
        step = max(1, a.batch_rows // (2 ** NG * a.n_bg))                             # test rows per batch
        Vi = None
        for r0 in range(0, T, step):
            idx = sel[r0:r0 + step]
            X = changed_rows(Fte[idx], Ftr[bg[r0:r0 + step]], vis)
            p = predict(clf, X, a.batch_rows).reshape(len(idx), 2 ** NG, a.n_bg, -1).mean(2)
            Vi = np.zeros((T,) + p.shape[1:]) if Vi is None else Vi
            Vi[r0:r0 + step] = p
        V = Vi if V is None else V + Vi
        del clf
        torch.cuda.empty_cache()
        print(f"  {ds} split {split} member {i}: cols {P} rows predicted {T * 2 ** NG * a.n_bg} "
              f"in {time.perf_counter() - t0:.0f}s", flush=True)
    V /= a.members
    full_test /= a.members
    full = 2 ** NG - 1
    assert np.allclose(V[:, full].sum(-1), 1, atol=1e-4)
    if V.shape[-1] == 2:
        target = np.ones(T, int)                                                      # P(positive)
        tm = dict(test_auroc=roc_auc_score(yte, full_test[:, 1]), test_auprc=average_precision_score(yte, full_test[:, 1]))
    else:
        target = V[:, full].argmax(1)                                                 # class from the full table
        tm = {}
    pt = full_test.argmax(1)
    tm.update(test_accuracy=accuracy_score(yte, pt), test_f1=f1_score(yte, pt, average="macro"))
    vp = V[np.arange(T), :, target]                                                   # (T, 128)
    vl = -np.log(np.clip(V[np.arange(T), :, yte[sel]], 1e-12, 1))                     # log loss per set
    phi, phil = shapley(vp), shapley(vl)
    err = max(np.abs(phi.sum(1) - (vp[:, full] - vp[:, 0])).max(), np.abs(phil.sum(1) - (vl[:, full] - vl[:, 0])).max())
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{ds.lower()}_split{split}.npz", V=V.astype(np.float32), sel=sel, bg=bg,
                        y=yte[sel], target=target, ncols=ncols, full_test=full_test.astype(np.float32),
                        phi=phi.astype(np.float32), phi_loss=phil.astype(np.float32), stats=np.array(STATS))
    base = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=ds, split=split,
                n_rows=T, n_bg=a.n_bg, members=a.members, fit_mode=a.fit_mode, gpu=gpu, host=host)
    rows = [dict(base, row="stat", stat=s, n_cols=ncols[:, k].mean(), mean_abs_shap=np.abs(phi[:, k]).mean(),
                 mean_shap=phi[:, k].mean(), mean_loss_shap=phil[:, k].mean(),
                 mean_abs_loss_shap=np.abs(phil[:, k]).mean()) for k, s in enumerate(STATS)]
    rows.append(dict(base, row="check", base=vp[:, 0].mean(), full=vp[:, full].mean(), max_additivity_err=err,
                     time_s=round(time.perf_counter() - t_start, 1),
                     notes="base/full = mean explained probability with all groups hidden / visible; "
                           "test_* = full-table metrics on the whole test set (same model, global seeds reset "
                           "before every predict call)", **tm))
    with open(out_dir / f"{ds.lower()}.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    print(f"[ok] {ds} split {split}: additivity err {err:.2e}, " + " ".join(f"{k} {v:.4f}" for k, v in tm.items()) +
          " | mean|SHAP| " + " ".join(f"{s} {r['mean_abs_shap']:.4f}" for s, r in zip(STATS, rows)) +
          f" | {time.perf_counter() - t_start:.0f}s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["P12", "P19", "PAM"])
    p.add_argument("--splits", default="1,2,3,4,5")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--n-bg", type=int, default=10)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="seed of the test-row / background-row draws")
    p.add_argument("--batch-rows", type=int, default=51_200, help="changed rows per predict_proba call")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--fit-mode", default="fit_preprocessors", choices=["fit_preprocessors", "fit_with_cache"])
    a = p.parse_args()
    import torch
    from stat_choice import model_args
    ea = model_args(None, 0)                                                           # 256-8-1, seed 0
    gpu, host = torch.cuda.get_device_name(0), socket.gethostname()
    done = set()
    out_dir = Path(a.out_dir)
    f = out_dir / f"{a.dataset.lower()}.csv"
    if f.exists():
        with open(f, newline="") as fh:
            done = {int(r["split"]) for r in csv.DictReader(fh) if r["row"] == "check"}
    n_fail = 0
    for split in map(int, a.splits.split(",")):
        if split in done:
            print(f"skip {a.dataset} split {split} (done)", flush=True)
            continue
        try:
            run_split(a.dataset, split, a, ea, gpu, host, out_dir)
        except Exception as e:
            n_fail += 1
            traceback.print_exc()
            print(f"FAILED {a.dataset} split {split}: {type(e).__name__}: {e}", flush=True)
    print(f"done, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
