"""Hidden-sensor test of the eval_featpfn.py methods (MASHT, catch22, MultiRocket + TabPFN-3 default), P12 / P19 / PAM.

    python scripts/eval_featpfn_drop.py --dataset P12 --split 1 --method ts2_mr --mr-kernels 6250 --tag full_v100

Features, kernels (seed = split), TabPFN settings and static columns are those of eval_featpfn.py (NO filling, NaN kept).
Fit once on the untouched train records, then predict the test records with 0 and 10..50 % random fixed sensors hidden
(drop_sensors "random", seed = split, as for every other method). All levels go through one predict call (test rows do not
see each other in TabPFN); the drop0 row is the check against eval_featpfn.py.
catch22: a hidden sensor has no readings -> its 22 columns NaN (exactly what recomputing gives).
Rows {method}_{tag}_drop0 / _rdrop10..50 -> results/raindrop_{p12,p19,pam}.csv. total_time = whole run (all 6 levels).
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from eval_raindrop import drop_sensors, npz_path  # noqa: E402

LEVELS = (0, 10, 20, 30, 40, 50)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--method", choices=["masht", "ts2_c22", "ts2_mr"], required=True)
    p.add_argument("--budget", type=int, default=2000)
    p.add_argument("--mr-kernels", type=int, default=6250)
    p.add_argument("--tag", required=True)
    p.add_argument("--rows-chunk", type=int, default=0,
                   help="transform this many records at a time (features are per record, so identical); 0 = all")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="smoke test: this many train / test records, nothing written")
    a = p.parse_args()

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from tabpfn import TabPFNClassifier

    from tsfm.model.masht_gpu import MaskedHydra, MaskedMultiRocket

    base = f"{a.method}_{a.tag}"
    sfx = lambda r: "drop0" if r == 0 else f"rdrop{r}"  # noqa: E731
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    with open(out, newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        done = {r["method"] for r in rd if r["split"] == str(a.split)}
    if all(f"{base}_{sfx(r)}" in done for r in LEVELS):
        print(f"skip {a.dataset} {base} split {a.split} (exists)")
        return 0

    d = np.load(npz_path(a.dataset))
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    n_all = len(tr) + len(te)
    if a.limit:
        tr, te = tr[:a.limit], te[:a.limit]
    X, y, S = d["X"], d["y"], d["static"]
    Xtr, yte = X[tr], y[te]
    drops = [drop_sensors(X[te], a.dataset, r / 100, "random", a.split) for r in LEVELS]
    t0 = time.perf_counter()
    if a.method == "ts2_c22":
        cache = npz_path(a.dataset).parent / f"c22_{a.dataset.lower()}.npy"
        if not cache.exists() and not a.limit:  # MIMIC3 / EICU: computed once, as eval_featpfn.py does for P12 / P19 / PAM
            from eval_featpfn import catch22_real
            jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 6))
            F = catch22_real(X, jobs)
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, F)
            os.replace(tmp, cache)
            cache.with_suffix(".time").write_text(f"{time.perf_counter() - t0:.1f} {jobs}")
            print(f"  catch22 {F.shape} computed in {time.perf_counter() - t0:.0f}s on {jobs} CPUs", flush=True)
        if a.limit and not cache.exists():
            from eval_featpfn import catch22_real
            F = np.full((len(X), X.shape[1] * 22), np.nan, np.float32)
            idx = np.concatenate([tr, te])
            F[idx] = catch22_real(X[idx], 2)
        else:
            F = np.load(cache)
        assert F.shape == (len(X), X.shape[1] * 22), F.shape
        Ftr, Ftes = F[tr], []
        for _, gone in drops:
            Z = F[te].reshape(len(te), X.shape[1], 22).copy()
            Z[:, list(gone)] = np.nan
            Ftes.append(Z.reshape(len(te), -1))
        info = "TS2 catch22 on real readings (cached), <3 readings -> NaN"
    else:
        if a.method == "masht":
            budget = 10_000 if n_all < 1000 else a.budget
            g = MaskedHydra.groups_for_budget(budget // 2, X.shape[-1])
            models = [MaskedMultiRocket(n_kernels=max(84, budget // 2 // 8), seed=a.split, device=a.device),
                      MaskedHydra(n_groups=g, seed=a.split, device=a.device)]
            info = f"MASHT masked: MultiRocket + Hydra g={g} (budget {budget})"
        else:
            models = [MaskedMultiRocket(n_kernels=a.mr_kernels, seed=a.split, device=a.device)]
            info = f"TS2 MultiROCKET masked n_kernels={a.mr_kernels}"
        for m in models:
            m.fit(Xtr)
        def feat(Z):
            k = a.rows_chunk or len(Z)
            return np.vstack([np.hstack([m.transform(Z[i:i + k]) for m in models]) for i in range(0, len(Z), k)])
        Ftr, Ftes = feat(Xtr), [feat(Z) for Z, _ in drops]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tf = time.perf_counter() - t0
    Fte = np.concatenate(Ftes).astype(np.float32)
    del Ftes
    if S.shape[1]:
        Ftr, Fte = np.hstack([Ftr, S[tr]]), np.hstack([Fte, np.tile(S[te], (len(LEVELS), 1))])
    Ftr, Fte = Ftr.astype(np.float32, copy=False), Fte.astype(np.float32, copy=False)
    X = Xtr = None  # host memory (EICU MultiRocket is large)
    print(f"  features {Ftr.shape} test {Fte.shape} nan {np.isnan(Fte).mean():.3f} in {tf:.0f}s", flush=True)

    t1 = time.perf_counter()
    clf = TabPFNClassifier(device=a.device, random_state=0, ignore_pretraining_limits=True).fit(Ftr, y[tr])
    step = 8000
    while True:
        try:
            proba = np.concatenate([clf.predict_proba(Fte[i:i + step]) for i in range(0, len(Fte), step)])
            break
        except torch.cuda.OutOfMemoryError:
            if step <= 1000:
                raise
            step //= 2
            torch.cuda.empty_cache()
            print(f"  out of memory: predict chunk -> {step}", flush=True)
    tp = time.perf_counter() - t1
    proba = proba.reshape(len(LEVELS), len(te), -1)
    for r, P, (_, gone) in zip(LEVELS, proba, drops):
        name = f"{base}_{sfx(r)}"
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method=name, split=a.split,
                   n_train=len(tr), n_test=len(te), n_features=Ftr.shape[1],
                   total_time=round(time.perf_counter() - t0, 1),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
                   notes=f"{info}; NaN kept; TabPFN default (estimators used {clf.n_estimators_}); "
                         f"feat {tf:.1f}s tabpfn {tp:.1f}s, both for all 6 levels"
                         + (f" | drop_ratio={r / 100} random fixed sensors {gone}" if gone else ""))
        pred = P.argmax(1)
        if P.shape[1] == 2:
            row.update(auroc=roc_auc_score(yte, P[:, 1]), auprc=average_precision_score(yte, P[:, 1]))
        else:
            row.update(accuracy=accuracy_score(yte, pred),
                       precision=precision_score(yte, pred, average="macro", zero_division=0),
                       recall=recall_score(yte, pred, average="macro"), f1=f1_score(yte, pred, average="macro"))
        if not a.limit and name not in done:
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)
        print(f"[ok] {a.dataset} {name} split {a.split} "
              + " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row)
              + f" time {row['total_time']}s (feat {tf:.0f}s, tabpfn {tp:.0f}s, est {clf.n_estimators_})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
