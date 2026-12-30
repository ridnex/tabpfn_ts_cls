"""Small-train test for the baselines, same subsets as ours (scripts/eval_prior.py --exp small, scripts/subsets.py).

    PYTHONPATH=src:scripts python scripts/eval_sample.py --dataset P12 --split 1 --method rocketpfn

Train = stratified random 5 / 10 / 25 / 50 % of the split's train rows (3 draws each), test unchanged.
--fracs may include 1 (full train once) to check that the paper numbers come back.
  rocketpfn  RocketPFN without filling, as in the paper (rocketpfn_masked_g1_gpu_v100): eval_pyr.run_rocketpfn with
             --rocket-no-norm --rocket-masked --groups 1, static appended. Kernels are random (data-free), so only the
             TabPFN context changes.
  mantis     frozen MantisV2 embeddings (cached, results/fm_emb/{ds}_mantis.npy) -> standardize + PCA 500 fitted on
             the subset (eval_fm.table) + static -> TabPFN-3 (all columns, 8 estimators), as fm_mantis_tabpfn.
  unishape   frozen UniShape zeroshot embeddings, 128-d per sensor (input and encoder as fm_frozen_new.py --fm unishape),
             computed once for all records and cached (results/fm_emb/{ds}_unishape.npy, file lock), then exactly as
             mantis (as unishape_tabpfn).
One row per (frac, draw) -> results/sample_raindrop.csv.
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from subsets import DRAWS, train_subset  # noqa: E402

OUT = ROOT / "results" / "sample_raindrop.csv"
FIELDS = ["timestamp", "dataset", "split", "method", "frac", "draw", "n_ctx", "auroc", "auprc", "accuracy",
          "precision", "recall", "f1", "n_test", "time", "gpu", "host"]
ROCKET_ARGS = ["--rocket-no-norm", "--rocket-masked", "--groups", "1"]


def unishape_emb(ds, X, bs=1024):
    """(n, C, L) -> (n, C, 128), cached; zero-series embedding where a sensor has no reading (as fm_frozen_new)."""
    import fcntl

    import torch

    from fm_embed import ffill, resize
    from unishape_load import build
    f = ROOT / "results" / "fm_emb" / f"{ds}_unishape.npy"
    with open(f.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)  # one task of the dataset encodes, the others wait and load
        if f.exists():
            return np.load(f)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        enc = build("zeroshot", 4).to(dev).eval()
        n, C, _ = X.shape
        r = resize(X.astype(np.float32)).reshape(n * C, -1)
        h = np.isfinite(r).any(1)
        E = np.empty((n * C, 128), np.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            E[~h] = enc(torch.zeros(1, 1, 512, device=dev)).float().cpu().numpy()
            idx = np.flatnonzero(h)
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                E[j] = enc(torch.from_numpy(ffill(r[j])).float()[:, None].to(dev)).float().cpu().numpy()
        E = E.reshape(n, C, 128)
        print(f"UniShape {ds}: encoded {n} records x {C} sensors in {time.perf_counter() - t0:.1f}s -> {f}", flush=True)
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, E)
        tmp.rename(f)
        return E


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--method", choices=["rocketpfn", "mantis", "unishape"], required=True)
    p.add_argument("--fracs", default="0.05,0.1,0.25,0.5")
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--dry", action="store_true", help="smoke test: nothing written")
    a = p.parse_args()

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    import eval_pyr
    from eval_fm import table
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import eval_pyr_args

    d = np.load(npz_path(a.dataset))
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"].astype(np.float32)
    ytr, yte = y[tr].astype(int), y[te].astype(int)
    if a.method == "rocketpfn":
        argv = sys.argv
        sys.argv = [argv[0], "--method", "rocketpfn", "--dataset", "x"] + ROCKET_ARGS
        ea = eval_pyr_args(eval_pyr)
        sys.argv = argv
        Xte = X[te]
    elif a.method == "mantis":
        E = np.load(ROOT / "results" / "fm_emb" / f"{a.dataset}_mantis.npy")
    else:
        E = unishape_emb(a.dataset, X)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    for fr in map(float, a.fracs.split(",")):
        for dr in range(1 if fr >= 1 else a.draws):
            pos = train_subset(ytr, a.split, fr, dr)
            sub = tr[pos]
            t0 = time.perf_counter()
            if a.method == "rocketpfn":
                ea.static = (S[sub], S[te]) if S.shape[1] else None
                proba = np.asarray(eval_pyr.run_rocketpfn(X[sub], y[sub], Xte, ea, {}))
            else:
                Ztr, Zte, _ = table(E, S, sub, te, 500)
                clf = eval_pyr.tabpfn(0, all_features=True).fit(Ztr, y[sub])
                proba = eval_pyr.predict_proba(clf, Zte)
            pred = proba.argmax(1)
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset,
                       split=a.split, method=a.method, frac=fr, draw=dr if fr < 1 else "", n_ctx=len(sub),
                       accuracy=accuracy_score(yte, pred),
                       precision=precision_score(yte, pred, average="macro", zero_division=0),
                       recall=recall_score(yte, pred, average="macro"), f1=f1_score(yte, pred, average="macro"),
                       n_test=len(te), time=round(time.perf_counter() - t0, 1), gpu=gpu, host=socket.gethostname())
            if proba.shape[1] == 2:
                row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
            new = not OUT.exists()
            with open(OUT if not a.dry else "/dev/null", "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[ok] {a.dataset} s{a.split} {a.method} frac {fr} draw {dr} n_ctx {len(sub)} " +
                  " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
                  f" {row['time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
