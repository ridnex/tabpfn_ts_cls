"""Clean timing on the Raindrop protocol (split 1): all methods, one GPU, one process.

    python scripts/time_raindrop.py --repeats 3

For each dataset (P12, P19, PAM) and method (flat TabPFN as is, RocketPFN no-norm, ours
interval K=512 / K=1024, `_ext` = 13 stats; `interval_k256_m8e1` = K=256, 8 members, 1 TabPFN
estimator each, default members 8 / estimators 8): one warmup on a small slice (numba JIT, CUDA init, file cache),
then --repeats timed full runs. Times per run:
    prep    = feature building (pool/interpolate + ROCKET, or interval questions); 0 for flat
    fit     = TabPFNClassifier.fit (checkpoint load from disk + its preprocessors; no training)
    predict = TabPFNClassifier.predict_proba on all test rows (reads the whole context)
Train time is 0 (no gradient updates). Rows go to results/timing_raindrop.csv
(one per timed run; failures such as OOM are recorded and the sweep continues).
Static columns are appended for P12/P19 as in the accuracy runs.
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_pyr import interpolate, nan_pool, predict_proba, tabpfn  # noqa: E402

NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz",
       "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz",
       "PAM": ROOT / "data/raindrop_pam/pam_raindrop.npz"}
OUT = ROOT / "results" / "timing_raindrop.csv"
FIELDS = ["timestamp", "dataset", "method", "run", "status", "prep_s", "fit_s", "predict_s",
          "total_s", "n_train", "n_test", "n_features", "metric", "gpu", "host", "notes"]


def sync():
    import torch
    torch.cuda.synchronize()


def with_static(F, S):
    return F if S is None else np.hstack([F, S]).astype(np.float32)


def members(feats, Str, Ste, ytr, seeds, all_features, n_est=0):
    """Shared loop: feats(i) -> (Ftr, Fte, prep seconds); fit / predict timed per member."""
    t = dict(prep_s=0.0, fit_s=0.0, predict_s=0.0)
    proba = 0.0
    for i in seeds:
        Ftr, Fte, tp = feats(i)
        t["prep_s"] += tp
        Ftr, Fte = with_static(Ftr, Str), with_static(Fte, Ste)
        t0 = time.perf_counter()
        clf = tabpfn(i, all_features, n_estimators=n_est).fit(Ftr, ytr)
        sync()
        t["fit_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = proba + predict_proba(clf, Fte)
        sync()
        t["predict_s"] += time.perf_counter() - t0
    return proba / len(seeds), t, Ftr.shape[1]


def run(method, Xtr, ytr, Xte, Str, Ste):
    if method == "flat":  # as is: raw flattened series, NaN kept, TabPFN defaults
        def feats(i):
            return Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1), 0.0
        return members(feats, Str, Ste, ytr, [0], False)
    if method == "rocketpfn_nonorm":
        from aeon.transformations.collection.convolution_based import Rocket
        t0 = time.perf_counter()
        Dtr = interpolate(nan_pool(Xtr, 2048)).astype(np.float64)
        Dte = interpolate(nan_pool(Xte, 2048)).astype(np.float64)
        base = time.perf_counter() - t0

        def feats(g):
            t0 = time.perf_counter()
            r = Rocket(n_kernels=1000, normalise=False, random_state=g, n_jobs=ARGS.n_jobs)
            Ztr = r.fit_transform(Dtr)
            Zte = r.transform(Dte)
            return Ztr, Zte, time.perf_counter() - t0 + (base if g == 0 else 0.0)
        return members(feats, Str, Ste, ytr, range(10), False)
    import re  # interval_k512 / interval_k1024 / interval_k512_ext / interval_k256_m8e1
    mt = re.fullmatch(r"interval_k(\d+)(?:_m(\d+)e(\d+))?(_ext)?", method)
    k, n_mem, n_est = int(mt[1]), int(mt[2] or 8), int(mt[3] or 0)
    from tsfm.model.intervals import STATS, STATS_EXT, interval_features, sample_questions
    n_stats = len(STATS_EXT if method.endswith("_ext") else STATS)
    Ptr, Pte = nan_pool(Xtr, 2048), nan_pool(Xte, 2048)
    C, L = Ptr.shape[1:]

    def feats(i):
        t0 = time.perf_counter()
        q = sample_questions(C, L, k, np.random.default_rng(i), n_stats)
        Ftr, Fte = interval_features(Ptr, q), interval_features(Pte, q)
        return Ftr, Fte, time.perf_counter() - t0
    return members(feats, Str, Ste, ytr, range(n_mem), True, n_est)


def score(ds, y, proba):
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    if ds == "PAM":
        return f"f1={f1_score(y, proba.argmax(1), average='macro'):.4f}"
    return f"auroc={roc_auc_score(y, proba[:, 1]):.4f} auprc={average_precision_score(y, proba[:, 1]):.4f}"


def write(row):
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="P12,PAM,P19")
    p.add_argument("--methods", default="flat,rocketpfn_nonorm,interval_k512,interval_k1024")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--n-jobs", type=int, default=6)
    ARGS = p.parse_args()
    import torch
    gpu = torch.cuda.get_device_name(0)
    for ds in ARGS.datasets.split(","):
        d = np.load(NPZ[ds])
        tr, te = d[f"s{ARGS.split}_train"], d[f"s{ARGS.split}_test"]
        X, y, S = d["X"], d["y"], d["static"]
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        Str, Ste = (S[tr], S[te]) if S.shape[1] else (None, None)
        for m in ARGS.methods.split(","):
            base = {"dataset": ds, "method": m, "n_train": len(tr), "n_test": len(te), "gpu": gpu,
                    "host": socket.gethostname()}
            try:  # warmup on a small slice (not recorded)
                w = slice(0, 200)
                run(m, Xtr[w], ytr[w], Xte[:100], None if Str is None else Str[w],
                    None if Ste is None else Ste[:100])
            except Exception as e:
                print(f"[warmup failed] {ds} {m}: {type(e).__name__}: {e}", flush=True)
            for r in range(1, ARGS.repeats + 1):
                row = dict(base, run=r, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                try:
                    torch.cuda.empty_cache()
                    t0 = time.perf_counter()
                    proba, t, nf = run(m, Xtr, ytr, Xte, Str, Ste)
                    row.update(status="ok", n_features=nf, metric=score(ds, yte, proba),
                               total_s=round(time.perf_counter() - t0, 1),
                               **{k: round(v, 1) for k, v in t.items()})
                except Exception as e:
                    traceback.print_exc()
                    oom = "out of memory" in str(e).lower()
                    row.update(status="oom" if oom else "failed", notes=f"{type(e).__name__}: {str(e)[:150]}")
                write(row)
                print(f"[{row['status']}] {ds} {m} run {r}: prep {row.get('prep_s')} fit {row.get('fit_s')} "
                      f"predict {row.get('predict_s')} total {row.get('total_s')} {row.get('metric', '')}",
                      flush=True)
                if row["status"] != "ok":
                    break  # same failure would repeat
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
