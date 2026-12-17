"""DAG / column-structure tests on REGULAR data (no missing values -> no missing-flag escape route).

    python scripts/eval_regular_dag.py --suite ucr --resample 0
    python scripts/eval_regular_dag.py --suite uea --resample 0 --datasets NATOPS --smoke --members 2

Ours 256-8-1 table (8 members x 256 random questions, seed = member, as eval_pyr.run_interval; no static).
Splits: resample 0 = official train / test; r > 0 = aeon stratified_resample_data(random_state=r).
UEA: per-channel z-score with train stats (as eval_regular_drop.py); UCR raw (already z-normalised).
Per member, value table V = z-score of the question columns (train mean / std), constant train columns
dropped (e.g. count: every window is full). prep_b adds 0/1 flags only for columns with NaN (normally none).
Tables (information always kept, except the noise reference):
  A                original table (not scaled, constant columns kept)            TabPFN, XGBoost
  B                V                                                              all
  rot<a>           V @ Q_a, Q_a = expm(a logm(Q)), Haar Q (seed 10_000 + member)   a = 0.25 0.5 0.75 1
  nl<a>            asinh(3 V @ Q1_a) @ Q2_a  (Q2 seed 50_000 + member), bijection  a = 0.5 1
  paired_s<s>_p<p> share p of columns (perm seed 60_000 + member, nested): r -> (r + s z, s z),
                   z ~ N(0, 1) (seed 70_000 + member)                             s = 1 3, p = 0.25 0.5 1
  width_s<s>_p1    r kept + extra column s z (width control)                      s = 1 3
  noise_s1_p1      r -> z (real information loss, reference)
Models: TabPFN-3 (default = ours, all features, 1 estimator), XGBoost (100 trees, depth 5), LogReg (L2,
information control). Probabilities averaged over members. Metrics: accuracy, balanced accuracy, log loss.
-> results/regular_dag.csv (one row per dataset x model x table; resumes per dataset)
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
from eval_rotate import prep_b, rotation_path  # noqa: E402

OUT = ROOT / "results" / "regular_dag.csv"
SUITES = {
    "ucr": ["Lightning7", "ArrowHead", "Car", "Ham", "MedicalImages", "SonyAIBORobotSurface2", "ECG200",
            "Earthquakes", "Fish", "UWaveGestureLibraryX"],
    "uea": ["HandMovementDirection", "LSST", "RacketSports", "SelfRegulationSCP1", "NATOPS"],
}
TABLES = (["A", "B"] + [f"rot{a}" for a in ("0.25", "0.5", "0.75", "1")] + ["nl0.5", "nl1"]
          + [f"paired_s{s}_p{p}" for s in (1, 3) for p in ("0.25", "0.5", "1")]
          + ["width_s1_p1", "width_s3_p1", "noise_s1_p1"])
PLAN = {"tabpfn3": TABLES, "xgboost": TABLES, "logreg": [t for t in TABLES if t != "A"]}
FIELDS = ["timestamp", "suite", "dataset", "resample", "model", "table", "accuracy", "balanced_accuracy",
          "log_loss", "n_train", "n_test", "n_classes", "n_values", "n_flags", "model_time", "gpu", "host"]


def pair_like(V, name, Zn, perm):
    """Exp-3 variants on the value table V (n, d); Zn (n, d) N(0, 1) noise."""
    kind, s, p = name.split("_")
    d = V.shape[1]
    sig, sel = float(s[1:]), perm[:round(float(p[1:]) * d)]
    z = sig * Zn[:, sel]
    if kind == "paired":
        out = V.copy()
        out[:, sel] = V[:, sel] + z
        return np.hstack([out, z])
    if kind == "width":
        return np.hstack([V, z])
    out = V.copy()
    out[:, sel] = Zn[:, sel]  # noise
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=list(SUITES), required=True)
    p.add_argument("--resample", type=int, default=0)
    p.add_argument("--datasets", default="", help="comma list (default: the suite's list)")
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="CPU: XGBoost / LogReg only, nothing written")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from aeon.benchmarking.resampling import stratified_resample_data
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

    import eval_pyr
    from eval_regular_drop import load, znorm
    from tsfm.model.intervals import STATS, sample_questions
    from tsfm.model.intervals_gpu import IntervalGPU

    dev = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "6"))
    names = a.datasets.split(",") if a.datasets else SUITES[a.suite]
    done = set()
    if OUT.exists() and not a.smoke:
        done = {r["dataset"] for r in csv.DictReader(open(OUT))
                if r["suite"] == a.suite and int(r["resample"]) == a.resample}
    plan = PLAN if not a.smoke else {m: PLAN[m] for m in ("xgboost", "logreg")}

    for name in names:
        if name in done:
            print(f"{name}: done, skip", flush=True)
            continue
        t_ds = time.perf_counter()
        Xtr, ytr, Xte, yte = load(a.suite, name)
        if a.resample > 0:
            Xtr, ytr, Xte, yte = stratified_resample_data(Xtr, ytr, Xte, yte, random_state=a.resample)
            Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
        if a.suite == "uea":
            Xtr, Xte = znorm(Xtr, Xte)
        classes, ytr_i = np.unique(ytr, return_inverse=True)
        yte_i = np.searchsorted(classes, yte)
        K = len(classes)
        C, L = Xtr.shape[1:]
        Gtr, Gte = IntervalGPU(Xtr, device=dev), IntervalGPU(Xte, device=dev)
        pre = []
        for i in range(a.members):
            q = sample_questions(C, L, a.k, np.random.default_rng(i), len(STATS))
            pre.append((Gtr.features(q).astype(np.float32), Gte.features(q).astype(np.float32)))
        del Gtr, Gte
        if dev == "cuda":
            torch.cuda.empty_cache()

        def tabpfn(Ftr, Fte, i):
            clf = eval_pyr.tabpfn(i, all_features=True, n_estimators=1)  # = ours 256-8-1
            return eval_pyr.predict_proba(clf.fit(Ftr, ytr_i), Fte)

        def xgboost(Ftr, Fte, i):
            return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                                     n_jobs=ncpu, random_state=i).fit(Ftr, ytr_i).predict_proba(Fte)

        def logreg(Ftr, Fte, i):
            return LogisticRegression(C=1.0, max_iter=5000).fit(Ftr, ytr_i).predict_proba(Fte)

        fns = {"tabpfn3": tabpfn, "xgboost": xgboost, "logreg": logreg}
        proba, tm = {}, {}
        for i, (Ftr, Fte) in enumerate(pre):
            t0 = time.perf_counter()
            Ztr, Zte, Mtr, Mte = prep_b(Ftr, Fte)
            keep = Ztr.std(0) > 1e-6
            Vtr, Vte = Ztr[:, keep], Zte[:, keep]
            d = Vtr.shape[1]
            r1, r2 = rotation_path(d, 10_000 + i), rotation_path(d, 50_000 + i)
            rz = np.random.default_rng(70_000 + i)
            Ntr, Nte = rz.normal(size=(len(Vtr), d)), rz.normal(size=(len(Vte), d))
            perm = np.random.default_rng(60_000 + i).permutation(d)

            def table(t):
                if t == "A":
                    return Ftr, Fte
                if t == "B":
                    vtr, vte = Vtr, Vte
                elif t.startswith("rot"):
                    Q = r1(float(t[3:]))
                    vtr, vte = Vtr @ Q, Vte @ Q
                elif t.startswith("nl"):
                    al = float(t[2:])
                    Q1, Q2 = r1(al), r2(al)
                    vtr, vte = np.arcsinh(3 * (Vtr @ Q1)) @ Q2, np.arcsinh(3 * (Vte @ Q1)) @ Q2
                else:
                    vtr, vte = pair_like(Vtr, t, Ntr, perm), pair_like(Vte, t, Nte, perm)
                return np.hstack([vtr, Mtr]).astype(np.float32), np.hstack([vte, Mte]).astype(np.float32)

            cache = {}
            for m, ts in plan.items():
                for t in ts:
                    if t not in cache:
                        cache[t] = table(t)
                    s = time.perf_counter()
                    pr = fns[m](*cache[t], i)
                    if pr.shape[1] != K:  # guard: a model must see every class
                        raise RuntimeError(f"{m} {t}: proba has {pr.shape[1]} classes, expected {K}")
                    proba[(t, m)] = proba.get((t, m), 0) + pr
                    tm[(t, m)] = tm.get((t, m), 0) + time.perf_counter() - s
            print(f"{name} r{a.resample} member {i}: {d} values + {Mtr.shape[1]} flags "
                  f"({Ftr.shape[1] - d} const dropped), {time.perf_counter() - t0:.0f}s", flush=True)

        rows = []
        for (t, m), pr in proba.items():
            pr = pr / a.members
            pred = pr.argmax(1)
            rows.append(dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), suite=a.suite,
                             dataset=name, resample=a.resample, model=m, table=t,
                             accuracy=accuracy_score(yte_i, pred), balanced_accuracy=balanced_accuracy_score(yte_i, pred),
                             log_loss=log_loss(yte_i, np.clip(pr, 1e-7, 1), labels=np.arange(K)),
                             n_train=len(ytr_i), n_test=len(yte_i), n_classes=K, n_values=d, n_flags=Mtr.shape[1],
                             model_time=round(tm[(t, m)], 1), gpu=gpu, host=socket.gethostname()))
        for r in sorted(rows, key=lambda r: (r["model"], TABLES.index(r["table"]))):
            print(f"  {name:24s} {r['model']:8s} {r['table']:15s} acc {r['accuracy']:.4f} "
                  f"logloss {r['log_loss']:.4f}", flush=True)
        print(f"{name}: {time.perf_counter() - t_ds:.0f}s", flush=True)
        if a.smoke:
            continue
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    print("[smoke] not written" if a.smoke else f"[ok] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
