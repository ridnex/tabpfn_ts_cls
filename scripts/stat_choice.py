"""Appendix study, Experiment 1: choice of the 7 statistics (remove one / add one).

Ours 256-8-1 (K=256, 8 members, 1 estimator, TabPFN-3, all features, GPU features, NaN kept, static columns),
normal setup (train = context, score on test), 5 Raindrop splits, P12 / P19 / PAM.
Data loading, static columns and the model call are the same as scripts/eval_raindrop*.py (run_interval).

One stat set per call:
  all        the 7 statistics (reference)
  no<stat>   the 7 minus one: questions on <stat> get a random kept stat         (--iv-stat-set=-<stat>)
  plus<stat> the 7 plus one extra: each question switches to it with prob 1/8  (--iv-stat-set=+<stat>)
Sensors / windows are those of the default draw for the seed, K is always 256.
--iv-seed changes the questions (and the stat-set streams); TabPFN's random_state stays the member index.

Writes its own CSV: results/stat_choice/<set>.csv (one row per dataset / split / seed, failures recorded too).
Runs that are already in that CSV with status ok are skipped, so a resubmit only does the missing ones.

  python scripts/stat_choice.py --set plusq10 --seeds 0,1,2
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
OUT_DIR = ROOT / "results" / "stat_choice"
FIELDS = ["timestamp", "dataset", "set", "spec", "seed", "split", "status", "auroc", "auprc", "accuracy", "f1",
          "n_train", "n_test", "n_features", "total_time", "gpu", "host", "notes", "error"]
BASE = ("mean", "std", "min", "max", "last", "slope", "count")
EXTRA = ("q10", "median", "q90", "dmean", "dmaxabs", "dstd")
SETS = ["all"] + [f"no{s}" for s in BASE] + [f"plus{s}" for s in EXTRA]


def spec_of(name: str) -> str | None:
    if name == "all":
        return None
    if name.startswith("no") and name[2:] in BASE:
        return "-" + name[2:]
    if name.startswith("plus") and name[4:] in EXTRA:
        return "+" + name[4:]
    raise ValueError(f"unknown set {name}; sets: {SETS}")


def load(ds: str, split: int):
    """(Xtr, ytr, Xte, yte, static or None) exactly as eval_raindrop_p12.py / eval_raindrop.py (no drop)."""
    import eval_raindrop
    import eval_raindrop_p12
    d = np.load(eval_raindrop_p12.NPZ if ds == "P12" else eval_raindrop.npz_path(ds))
    tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    static = (S[tr], S[te]) if S.shape[1] else None  # P12 9 / P19 6 static columns, PAM none
    return X[tr], y[tr], X[te], y[te], static


def model_args(spec: str | None, seed: int):
    """eval_pyr's argument namespace for 256-8-1 (+ stat set, seed), built like eval_raindrop*.py does."""
    import eval_pyr
    from eval_raindrop_p12 import eval_pyr_args
    argv = ["--method", "interval", "--dataset", "x", "--iv-gpu", "--iv-k", "256", "--iv-members", "8",
            "--iv-estimators", "1", "--iv-seed", str(seed)] + ([f"--iv-stat-set={spec}"] if spec else [])
    old = sys.argv
    sys.argv = [old[0]] + argv
    try:
        ea = eval_pyr_args(eval_pyr)
    finally:
        sys.argv = old
    eval_pyr.STUDENT = ea.student
    eval_pyr.NO_SHUFFLE = ea.no_feature_shuffle
    return ea


def done_runs(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(r["dataset"], int(r["split"]), int(r["seed"])) for r in csv.DictReader(f) if r["status"] == "ok"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--datasets", default="P12,P19,PAM")
    p.add_argument("--splits", default="1,2,3,4,5")
    p.add_argument("--out", default=None, help="CSV path (default results/stat_choice/<set>.csv)")
    a = p.parse_args()
    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

    import eval_pyr
    spec = spec_of(a.set)
    out = Path(a.out) if a.out else OUT_DIR / f"{a.set}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_runs(out)
    gpu, host = torch.cuda.get_device_name(0), socket.gethostname()
    print(f"set {a.set} (spec {spec}) seeds {a.seeds} -> {out}; GPU {gpu} host {host}", flush=True)
    n_fail = 0
    for ds in a.datasets.split(","):
        for split in map(int, a.splits.split(",")):
            for seed in map(int, a.seeds.split(",")):
                if (ds, split, seed) in done:
                    print(f"skip {ds} split {split} seed {seed} (done)", flush=True)
                    continue
                row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": ds,
                       "set": a.set, "spec": spec or "", "seed": seed, "split": split, "gpu": gpu, "host": host}
                t0 = time.perf_counter()
                try:
                    Xtr, ytr, Xte, yte, static = load(ds, split)
                    ea = model_args(spec, seed)
                    ea.static = static
                    proba = np.asarray(eval_pyr.run_interval(Xtr, ytr, Xte, ea, row))
                    pred = proba.argmax(1)
                    if proba.shape[1] == 2:
                        row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
                    row.update(status="ok", accuracy=accuracy_score(yte, pred), f1=f1_score(yte, pred, average="macro"),
                               n_train=len(ytr), n_test=len(yte))
                    msg = " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row)
                    print(f"[ok] {ds} {a.set} split {split} seed {seed} {msg} "
                          f"time {time.perf_counter() - t0:.1f}s", flush=True)
                except Exception as e:  # recorded, never skipped silently
                    n_fail += 1
                    row.update(status="failed", error=f"{type(e).__name__}: {e}"[:500])
                    traceback.print_exc()
                    print(f"FAILED {ds} {a.set} split {split} seed {seed}: {row['error']}", flush=True)
                row["total_time"] = round(time.perf_counter() - t0, 1)
                new = not out.exists()
                with open(out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                    if new:
                        w.writeheader()
                    w.writerow(row)
                torch.cuda.empty_cache()
    print(f"done, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
