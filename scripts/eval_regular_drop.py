"""Regular datasets with discarded data: ours (256-8-1) vs RocketPFN masked g1. NaN kept, nothing filled.

    python scripts/eval_regular_drop.py --suite uea --exp A --ratio 0.3 --seed 1 --method interval --tag k256_m8e1_gpu \
        --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1
    python scripts/eval_regular_drop.py --suite ucr --exp B --ratio 0.5 --seed 2 --method rocketpfn --tag masked_g1 \
        --rocket-no-norm --rocket-masked --groups 1

Experiments (official train / test split, one row per dataset in --out):
  A (uea only): missing CHANNELS, test only. round(ratio * C) channels -> NaN in every test series; the
     channels are a uniformly random fixed set, one permutation per seed (nested over ratios), as the
     Raindrop random sensor drop (eval_raindrop_p12.drop_sensors). Train untouched.
  B (uea / ucr): missing VALUES, train and test. In every series int(len * ratio) random time steps -> NaN
     in all channels at once (Neural CDE style); len = the series' own length (JapaneseVowels varies).
     rng = default_rng([seed, round(100 * ratio), crc32(dataset)]), series in order train then test.
  D (uea / ucr): as B, but TEST only (train complete): int(len * ratio) random time steps -> NaN in every
     test series. Same rng; the train series still draw from it first, so the test drops equal B's.
Data: uea = 10 UEA datasets with >= 6 channels from data/uea (.ts); unequal length is NaN-padded at the
end. Per-channel z-score with TRAIN statistics of the observed values (NaN ignored), after the drop.
ucr = the 92-dataset UCR pool (raw, already z-normalised, as eval_ucr_interval.py).
Extra eval_pyr flags pass through. Static: none. Metric: accuracy (+ balanced accuracy).
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_raindrop_p12 import drop_sensors, eval_pyr_args  # noqa: E402

TABPFN_REPO = Path("/ibex/user/zharkyy/TabPFN")
UEA = ["ArticularyWordRecognition", "BasicMotions", "Cricket", "LSST", "NATOPS", "RacketSports",
       "FingerMovements", "HandMovementDirection", "JapaneseVowels", "SelfRegulationSCP1"]
FIELDS = ["timestamp", "suite", "exp", "dataset", "ratio", "seed", "method", "accuracy", "balanced_accuracy",
          "n_train", "n_test", "n_channels", "length", "n_classes", "nan_train", "nan_test", "dropped",
          "feature_time", "tabpfn_time", "total_time", "gpu", "host", "notes"]


def pad(X) -> np.ndarray:
    """aeon output (array or list of (C, L_i)) -> (n, C, L_max) float32, NaN after each series' end."""
    if not isinstance(X, list):
        return np.asarray(X, np.float32)
    L = max(x.shape[1] for x in X)
    out = np.full((len(X), X[0].shape[0], L), np.nan, np.float32)
    for i, x in enumerate(X):
        out[i, :, :x.shape[1]] = x
    return out


def load(suite: str, name: str):
    from aeon.datasets import load_classification, load_from_ts_file
    if suite == "uea":
        (Xtr, ytr), (Xte, yte) = (load_from_ts_file(str(ROOT / "data" / "uea" / name / f"{name}_{s}.ts"))
                                  for s in ("TRAIN", "TEST"))
        if isinstance(Xtr, list) or isinstance(Xte, list):  # pad both to one common length
            L = max(x.shape[-1] for x in list(Xtr) + list(Xte))
            Xtr, Xte = (pad([*X, np.zeros((X[0].shape[0], L))])[:-1] for X in (list(Xtr), list(Xte)))
    else:
        d = str(TABPFN_REPO / "data" / "ucr")
        Xtr, ytr = load_classification(name, split="train", extract_path=d)
        Xte, yte = load_classification(name, split="test", extract_path=d)
    return pad(Xtr), np.asarray(ytr), pad(Xte), np.asarray(yte)


def drop_steps(X: np.ndarray, ratio: float, rng) -> np.ndarray:
    """In every series, int(len * ratio) random time steps -> NaN in all channels (len = own length)."""
    X = X.copy()
    for i in range(len(X)):
        n = int(np.isfinite(X[i]).any(0).nonzero()[0].max() + 1) if np.isfinite(X[i]).any() else 0
        k = int(n * ratio)
        if k:
            X[i][:, rng.choice(n, k, replace=False)] = np.nan
    return X


def znorm(Xtr, Xte):
    mu = np.nanmean(Xtr, axis=(0, 2), keepdims=True)
    sd = np.nanstd(Xtr, axis=(0, 2), keepdims=True)
    mu, sd = np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return ((Xtr - mu) / sd).astype(np.float32), ((Xte - mu) / sd).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["uea", "ucr"], required=True)
    p.add_argument("--exp", choices=["A", "B", "D"], required=True)
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--method", choices=["interval", "rocketpfn"], required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--datasets", default="", help="comma list (default: whole suite)")
    p.add_argument("--out", default=str(ROOT / "results" / "regular_drop.csv"))
    p.add_argument("--dry", action="store_true", help="prepare + print the drop only, no model")
    args, rest = p.parse_known_args()
    assert not (args.exp == "A" and args.suite == "ucr"), "A (channel drop) needs multivariate data"

    import eval_pyr
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    ea.static = None
    method = args.method + (f"_{args.tag}" if args.tag else "")
    names = args.datasets.split(",") if args.datasets else (
        UEA if args.suite == "uea" else
        [e["name"] for e in json.loads((TABPFN_REPO / "configs" / "ucr92.json").read_text())["datasets"]])
    out = Path(args.out)
    key = lambda r: (r["suite"], r["exp"], r["dataset"], f"{float(r['ratio']):.2f}", str(r["seed"]), r["method"])  # noqa: E731
    done = {key(r) for r in csv.DictReader(open(out)) if r.get("accuracy")} if out.exists() else set()  # failed rows rerun
    if not args.dry:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    else:
        gpu = "cpu"
    for name in names:
        row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "suite": args.suite,
               "exp": args.exp, "dataset": name, "ratio": args.ratio, "seed": args.seed, "method": method,
               "gpu": gpu, "host": socket.gethostname()}
        if key(row) in done:
            continue
        t0 = time.perf_counter()
        try:
            Xtr, ytr, Xte, yte = load(args.suite, name)
            dropped = ""
            if args.ratio > 0 and args.exp == "A":
                Xte, gone = drop_sensors(Xte, name, args.ratio, "random", args.seed)
                dropped = " ".join(map(str, gone))
            elif args.ratio > 0:
                rng = np.random.default_rng([args.seed, round(100 * args.ratio), zlib.crc32(name.encode())])
                Dtr = drop_steps(Xtr, args.ratio, rng)  # always drawn first, so D's test drops = B's
                Xtr, Xte = (Dtr if args.exp == "B" else Xtr), drop_steps(Xte, args.ratio, rng)
            if args.suite == "uea":
                Xtr, Xte = znorm(Xtr, Xte)
            classes, ytr_i = np.unique(ytr, return_inverse=True)
            row.update(n_train=len(ytr), n_test=len(yte), n_channels=Xtr.shape[1], length=Xtr.shape[2],
                       n_classes=len(classes), nan_train=round(float(np.isnan(Xtr).mean()), 4),
                       nan_test=round(float(np.isnan(Xte).mean()), 4), dropped=dropped)
            if args.dry:
                print(f"  {name:26s} {Xtr.shape} {Xte.shape} nan tr {row['nan_train']} te {row['nan_test']} "
                      f"dropped [{dropped}]", flush=True)
                continue
            info = {}
            run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn}[args.method]
            proba = np.asarray(run(Xtr, ytr_i, Xte, ea, info))
            pred = classes[proba.argmax(1)]
            from sklearn.metrics import accuracy_score, balanced_accuracy_score
            row.update(accuracy=float(accuracy_score(yte, pred)),
                       balanced_accuracy=float(balanced_accuracy_score(yte, pred)),
                       feature_time=round(info.get("feature_time", 0.0), 2),
                       tabpfn_time=round(info.get("tabpfn_time", 0.0), 2),
                       total_time=round(time.perf_counter() - t0, 2), notes=info.get("notes", ""))
            print(f"  {name:26s} acc={row['accuracy']:.4f} {row['total_time']:7.1f}s", flush=True)
        except Exception as exc:  # one dataset dying must not cost the rest
            print(f"  {name:26s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            row["notes"] = f"FAILED {type(exc).__name__}: {exc}"[:300]
            if not args.dry:
                import torch
                torch.cuda.empty_cache()
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
