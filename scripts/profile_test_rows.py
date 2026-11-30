"""Does TabPFN-3 predict the test rows in parallel? Time predict_proba for 1 / 10 / 100 / 1000 / all test rows.

    PYTHONPATH=src python scripts/profile_test_rows.py            # P12 + P19, Raindrop split 1
    PYTHONPATH=src python scripts/profile_test_rows.py --datasets P12 --sizes 1,100,1000,10000,30000,100000 --tag big
(sizes above the real test set repeat the test rows: rows never attend to each other, so the timing is valid)
Our table (256-8-1, static included) is built by the SAME code as the results (eval_pyr.run_interval);
the first member's TabPFNClassifier (1 estimator, all columns, default fit_mode="fit_preprocessors")
is then re-used: fit once more (timed), and predict_proba on the first n test rows.
Each size: 1 warm-up call, then the median of 5 calls (torch.cuda.synchronize around each).
-> results/profile_test_rows{_tag}.csv, results/profile_test_rows{_tag}.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
ARGS = ["--method", "interval", "--iv-gpu", "--iv-k", "256", "--iv-members", "8", "--iv-estimators", "1"]
SIZES = [1, 10, 100, 1000]
REPS = 5


class Grab:
    """Wraps a TabPFNClassifier and keeps the first one built (with its train / test tables)."""
    first: dict = {}

    def __init__(self, clf):
        self.clf = clf

    def fit(self, X, y):
        self.Xtr, self.ytr = X, y
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X):
        if not Grab.first:
            Grab.first = dict(clf=self.clf, Xtr=self.Xtr, ytr=self.ytr, Xte=X)
        return self.clf.predict_proba(X)

    def __getattr__(self, k):
        return getattr(self.clf, k)


def timed(f):
    import torch
    f()  # warm-up (same shape)
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts))


def one(ds, sizes):
    import torch

    import eval_pyr
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import eval_pyr_args

    d = np.load(npz_path(ds))
    tr, te = d["s1_train"], d["s1_test"]
    X, y, S = d["X"], d["y"], d["static"]
    sys.argv = [sys.argv[0], "--dataset", "x"] + ARGS
    ea = eval_pyr_args(eval_pyr)
    ea.static = (S[tr], S[te]) if S.shape[1] else None
    Grab.first = {}
    orig = eval_pyr.tabpfn
    eval_pyr.tabpfn = lambda *a, **k: Grab(orig(*a, **k))
    try:
        t0 = time.perf_counter()
        eval_pyr.run_interval(X[tr], y[tr], X[te], ea, {})
        print(f"[{ds}] built the table + full 256-8-1 run in {time.perf_counter() - t0:.0f}s", flush=True)
    finally:
        eval_pyr.tabpfn = orig
    g = Grab.first
    clf, Xtr, ytr, Xte = g["clf"], g["Xtr"], g["ytr"], g["Xte"]
    print(f"[{ds}] train {Xtr.shape}, test {Xte.shape}, n_estimators used {clf.n_estimators_}, "
          f"fit_mode {clf.fit_mode}", flush=True)

    fit_med, fit_min = timed(lambda: clf.fit(Xtr, ytr))
    print(f"[{ds}] fit: median {fit_med:.3f}s (min {fit_min:.3f}s)", flush=True)
    rows = []
    gpu = torch.cuda.get_device_name(0)
    for n in sizes or SIZES + [len(Xte)]:
        if not sizes and n > len(Xte):
            continue
        Xn = np.resize(Xte, (n, Xte.shape[1])) if n > len(Xte) else Xte[:n]  # repeat rows past the real test set
        torch.cuda.reset_peak_memory_stats()
        med, mn = timed(lambda: clf.predict_proba(Xn))
        peak = torch.cuda.max_memory_allocated() / 1e9
        rows.append(dict(dataset=ds, n_train=len(Xtr), n_cols=Xtr.shape[1], n_test=n, fit_s=fit_med,
                         predict_s=med, predict_min_s=mn, ms_per_row=1000 * med / n, peak_gb=peak, gpu=gpu))
        print(f"[{ds}] n_test {n:5d}: predict median {med:.3f}s (min {mn:.3f}s), {1000 * med / n:9.2f} ms/row, "
              f"peak {peak:.1f} GB", flush=True)
    return rows


def plot(df, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for ds, c in (("P12", "#1f77b4"), ("P19", "#d62728")):
        t = df[df.dataset == ds]
        if len(t):
            ax.plot(t.n_test, t.predict_s, "o-", color=c, label=f"{ds} predict (train {t.n_train.iloc[0]:,})")
            ax.axhline(t.fit_s.iloc[0], color=c, ls=":", lw=1, label=f"{ds} fit")
    ax.set(xscale="log", xlabel="number of test rows", ylabel="seconds per call", ylim=(0, None),
           title="TabPFN-3, 1 estimator, our table")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / f"{name}.png")


def main() -> int:
    import pandas as pd
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="P12,P19")
    p.add_argument("--sizes", default="", help="comma list of test-row counts (default 1,10,100,1000,all)")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    sizes = [int(v) for v in a.sizes.split(",") if v]
    name = "profile_test_rows" + (f"_{a.tag}" if a.tag else "")
    rows = []
    for ds in a.datasets.split(","):
        rows += one(ds, sizes)
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    plot(df, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
