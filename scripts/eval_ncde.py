"""Neural CDE protocol (Kidger et al. 2020): CharacterTrajectories with dropped points, PhysioNet 2019 sepsis.

    python scripts/eval_ncde.py --dataset chartraj --prep
    python scripts/eval_ncde.py --dataset chartraj --missing 0.3 --method interval
    python scripts/eval_ncde.py --dataset sepsis --prep
    python scripts/eval_ncde.py --dataset sepsis --oi --method interval      # observational intensity
    python scripts/eval_ncde.py --dataset sepsis --method rocketpfn --rocket-no-norm   # no OI

Replicates github.com/patrick-kidger/NeuralCDE experiments/datasets:
- chartraj: UEA train+test merged (2,858 series, 3 channels, 20 classes), each series padded to
  182 with its last value; per series int(182 * missing) random time steps set to NaN (all channels,
  torch generator seed 56789, series in file order); labels numbered by first appearance.
  Metric: test accuracy.
- sepsis: PhysioNet 2019 training sets A+B, first 72 ICU hours on the hourly ICULOS grid (gaps NaN),
  label = any SepsisLabel in those hours, patients with > 2 rows; 34 time series + static
  (age, gender, unit1, unit2, hospadmtime; NaN units -> 0). Files read in sorted order (NCDE used
  os.listdir, so its exact patient order is not reproducible). Metric: AUROC (+ AUPRC).
  --oi (observational intensity): methods may see where values were measured -- NaN kept for
  interval / flat; RocketPFN gets NCDE's intensity channels (cumulative observation count per
  channel); static + unit1/unit2 observed flags. Without --oi every method gets the linearly
  interpolated series (no NaN; 0 = train mean outside the observed range) and 5 static columns.
Both: per-channel z-normalisation with train statistics; stratified 70/15/15 split with
sklearn random_state 0 then 1 (as NCDE). Train rows are the TabPFN context; val unused.
NCDE's 5 repeats are training seeds on one fixed split; ours has no training, so one run.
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
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data"
OUT = ROOT / "results" / "ncde.csv"


def split_idx(y):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, tv, _, ytv = train_test_split(idx, y, train_size=0.7, random_state=0, shuffle=True, stratify=y)
    va, te = train_test_split(tv, train_size=0.5, random_state=1, shuffle=True, stratify=ytv)
    return tr, va, te


def normalise(X, tr):
    """(n, C, L) per-channel z-score with train statistics (NaN ignored), as NCDE."""
    mu = np.nanmean(X[tr], axis=(0, 2), keepdims=True)
    sd = np.nanstd(X[tr], axis=(0, 2), ddof=1, keepdims=True)
    return ((X - mu) / (sd + 1e-5)).astype(np.float32)


def prep_chartraj():
    import torch
    from aeon.datasets import load_classification
    parts = [load_classification("CharacterTrajectories", split=s, extract_path=str(DATA / "uea")) for s in ("train", "test")]
    series = [x for X, _ in parts for x in X]
    labels = np.concatenate([y for _, y in parts])
    L = max(x.shape[1] for x in series)
    X0 = np.stack([np.concatenate([x, np.repeat(x[:, -1:], L - x.shape[1], 1)], 1) for x in series]).astype(np.float32)
    order = {}
    y = np.array([order.setdefault(v, len(order)) for v in labels])
    tr, va, te = split_idx(y)
    out = {}
    for rate in (0.3, 0.5, 0.7):
        X = torch.tensor(X0).transpose(1, 2).clone()  # (n, L, C) as NCDE
        g = torch.Generator().manual_seed(56789)
        for Xi in X:
            rm = torch.randperm(X.size(1), generator=g)[:int(X.size(1) * rate)].sort().values
            Xi[rm] = float("nan")
        out[f"X{int(rate * 100)}"] = normalise(X.transpose(1, 2).numpy(), tr)
    np.savez_compressed(DATA / "ncde_chartraj.npz", y=y, tr=tr, va=va, te=te, **out)
    print(f"chartraj: {X0.shape} classes {len(order)} split {len(tr)}/{len(va)}/{len(te)} "
          f"missing {[round(float(np.isnan(out[k]).mean()), 3) for k in sorted(out)]}")


def prep_sepsis():
    import math
    files = sorted((DATA / "ncde_sepsis" / "raw").glob("training_set*/p*.psv"))
    Xs, S, y = [], [], []
    for f in files:
        rows, label, prev = [], 0.0, 0
        lines = f.read_text().splitlines()[1:]
        for line in lines:
            v = line.split("|")
            assert len(v) == 41
            *tv, age, gender, unit1, unit2, hosp, iculos, lab = v
            iculos = int(iculos)
            if iculos > 72:
                break
            rows += [[math.nan] * 34] * (iculos - prev - 1)
            prev = iculos
            rows.append([float(t) for t in tv])
            label = max(label, float(lab))
        u1, u2, hosp = float(unit1), float(unit2), float(hosp)
        st = [float(age), float(gender), 0.0 if math.isnan(u1) else u1, 0.0 if math.isnan(u2) else u2,
              0.0 if math.isnan(hosp) else hosp, float(not math.isnan(u1)), float(not math.isnan(u2))]
        if len(rows) > 2:
            Xs.append(rows); S.append(st); y.append(label)
    L = max(len(r) for r in Xs)
    X = np.full((len(Xs), L, 34), np.nan, np.float32)
    for i, r in enumerate(Xs):
        X[i, :len(r)] = r
    X = X.transpose(0, 2, 1)
    y = np.array(y, int)
    tr, va, te = split_idx(y)
    np.savez_compressed(DATA / "ncde_sepsis.npz", X=normalise(X, tr), S=np.array(S, np.float32), y=y,
                        tr=tr, va=va, te=te)
    print(f"sepsis: files {len(files)} kept {len(y)} X {X.shape} pos {y.mean():.3f} "
          f"missing {np.isnan(X).mean():.3f} split {len(tr)}/{len(va)}/{len(te)}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["chartraj", "sepsis"], required=True)
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["interval", "rocketpfn", "flat"])
    p.add_argument("--missing", type=float, default=0.3, help="chartraj: 0.3 / 0.5 / 0.7")
    p.add_argument("--oi", action="store_true", help="sepsis: observational intensity available")
    p.add_argument("--tag", default="")
    args, rest = p.parse_known_args()
    if args.prep:
        {"chartraj": prep_chartraj, "sepsis": prep_sepsis}[args.dataset]()
        return 0

    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

    import eval_pyr
    from eval_raindrop_p12 import eval_pyr_args
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    d = np.load(DATA / f"ncde_{args.dataset}.npz")
    tr, te, y = d["tr"], d["te"], d["y"]
    if args.dataset == "chartraj":
        X, setting = d[f"X{int(round(args.missing * 100))}"], f"drop{int(round(args.missing * 100))}"
        ea.static = None
    else:
        X, S = d["X"], d["S"]
        setting = "OI" if args.oi else "noOI"
        if args.oi:
            if args.method == "rocketpfn":  # NCDE intensity channels: cumulative observation count
                X = np.concatenate([X, np.cumsum(np.isfinite(X), -1, dtype=np.float32)], 1)
        else:
            X = eval_pyr.interpolate(X)
            S = S[:, :5]
        ea.static = (S[tr], S[te])
    name = args.method + ("_nonorm" if args.method == "rocketpfn" and ea.rocket_no_norm else "") \
        + (f"_{args.tag}" if args.tag else "")
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": args.dataset,
           "setting": setting, "method": name, "n_train": len(tr), "n_test": len(te),
           "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    print(f"[run] {args.dataset} {setting} {name} X {X.shape} nan {np.isnan(X).mean():.3f}", flush=True)
    t0 = time.perf_counter()
    if args.method == "flat":  # flat has no static hook: append static as columns here
        Ftr, Fte = eval_pyr.add_static(X[tr].reshape(len(tr), -1), X[te].reshape(len(te), -1), ea)
        clf = eval_pyr.tabpfn(0).fit(Ftr, y[tr])
        proba = eval_pyr.predict_proba(clf, Fte)
        row.update(feature_time=0.0, tabpfn_time=time.perf_counter() - t0, n_features=Ftr.shape[1])
    else:
        run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn}[args.method]
        proba = np.asarray(run(X[tr], y[tr], X[te], ea, row))
    yt = y[te]
    row["accuracy"] = accuracy_score(yt, proba.argmax(1))
    if args.dataset == "sepsis":
        row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
    row["total_time"] = round(time.perf_counter() - t0, 1)
    for k in ("feature_time", "tabpfn_time"):
        row[k] = round(row.get(k, 0.0), 1)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "dataset", "setting", "method", "accuracy", "auroc", "auprc",
                                          "n_train", "n_test", "n_features", "feature_time", "tabpfn_time",
                                          "total_time", "gpu", "host", "notes"], extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {args.dataset} {setting} {name} acc {row['accuracy']:.4f}"
          + (f" auroc {row['auroc']:.4f} auprc {row['auprc']:.4f}" if "auroc" in row else "")
          + f" prep {row['feature_time']}s tabpfn {row['tabpfn_time']}s total {row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
