"""Parameter M: ours K=256, 1 estimator (all features), GPU features, static, M members in {1,4,8,16}.

    python scripts/param_m.py --dataset P12 --split 1

One fresh process per split (sbatch loops the splits), one GPU:
  1. cold run, M=1: timed from process start (imports, CUDA init, checkpoint load, features, fit, predict)
  2. warm runs, M = 1, 4, 8, 16: features + fit + predict, model already loaded once
startup = cold M=1 - warm M=1 (one-time cost). End-to-end for any M = startup + warm time.
Accuracy from the warm runs. Rows -> results/raindrop_{p12,p19}.csv, tag interval_k256_m{M}e1_gpu_warm_a100,
total_time = warm time, notes carry startup and cold time.
"""
from __future__ import annotations

import time

T_START = time.perf_counter()

import argparse  # noqa: E402
import csv  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MS = (1, 4, 8, 16)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, required=True)
    args = p.parse_args()

    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import eval_pyr_args

    sys.argv = [sys.argv[0], "--method", "interval", "--dataset", "x",
                "--iv-gpu", "--iv-k", "256", "--iv-estimators", "1", "--iv-members", "1"]
    ea = eval_pyr_args(eval_pyr)
    eval_pyr.STUDENT = ea.student
    eval_pyr.NO_SHUFFLE = ea.no_feature_shuffle
    d = np.load(npz_path(args.dataset))
    tr, te = d[f"s{args.split}_train"], d[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ea.static = (S[tr], S[te])

    def run(m):
        ea.iv_members = m
        info = {}
        torch.cuda.synchronize()
        t = time.perf_counter()
        proba = np.asarray(eval_pyr.run_interval(X[tr], y[tr], X[te], ea, info))
        torch.cuda.synchronize()
        return proba, time.perf_counter() - t, info

    cold_proba, _, _ = run(1)
    cold = time.perf_counter() - T_START
    rows = []
    for m in MS:
        proba, warm, info = run(m)
        if m == 1:  # GPU inference is not bit-exact between runs: report the gap, never abort the run
            gap = float(np.abs(proba - cold_proba).max())
            gap_auc = abs(roc_auc_score(y[te], proba[:, 1]) - roc_auc_score(y[te], cold_proba[:, 1]))
            print(f"cold vs warm M=1: max prob gap {gap:.2e}, AUROC gap {gap_auc:.2e}", flush=True)
        rows.append(dict(m=m, proba=proba, warm=warm, info=info))
    startup = cold - rows[0]["warm"]

    out = ROOT / "results" / f"raindrop_{args.dataset.lower()}.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "split", "auroc", "auprc", "accuracy",
                                          "precision", "recall", "f1", "n_train", "n_test", "n_features",
                                          "total_time", "gpu", "host", "notes"], extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            pr = r["proba"][:, 1]
            row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "method": f"interval_k256_m{r['m']}e1_gpu_warm_a100", "split": args.split,
                   "auroc": roc_auc_score(y[te], pr), "auprc": average_precision_score(y[te], pr),
                   "accuracy": float((r["proba"].argmax(1) == y[te]).mean()),
                   "n_train": len(tr), "n_test": len(te), "n_features": r["info"].get("n_features", ""),
                   "total_time": round(r["warm"], 2), "gpu": torch.cuda.get_device_name(0),
                   "host": socket.gethostname(),
                   "notes": f"Parameter M: warm time (features+fit+predict, model loaded); "
                            f"startup {startup:.2f}s (cold M1 {cold:.2f}s from process start - warm M1); "
                            f"cold vs warm M1 max prob gap {gap:.1e}, AUROC gap {gap_auc:.1e}"}
            w.writerow(row)
            print(f"[ok] {args.dataset} split {args.split} M={r['m']:2d} AUROC {row['auroc']:.4f} "
                  f"AUPRC {row['auprc']:.4f} warm {r['warm']:.2f}s", flush=True)
    print(f"[ok] {args.dataset} split {args.split} startup {startup:.2f}s cold M1 {cold:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
