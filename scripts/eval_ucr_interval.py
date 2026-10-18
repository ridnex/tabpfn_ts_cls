"""Interval method (eval_pyr run_interval) on the 92-dataset UCR pool, one resample.

    python scripts/eval_ucr_interval.py --resample 0 --out results/ucr_interval_k512/resample_00.csv
    python scripts/stage0_report.py results/ucr_interval_k512

Regular, complete series: every window is full, so this tests the method without its
missing-value advantage. Same row format as eval_ucr.py, so stage0_report.py compares
it against flat / RocketPFN (matched resamples). Extra eval_pyr flags (--iv-k ...) pass through.
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_ucr import FIELDS, TABPFN_REPO, append_row  # noqa: E402
from eval_raindrop_p12 import eval_pyr_args  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--resample", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", default=str(TABPFN_REPO / "configs" / "ucr92.json"))
    p.add_argument("--data-dir", default=str(TABPFN_REPO / "data" / "ucr"))
    args, rest = p.parse_known_args()

    import torch
    from aeon.benchmarking.resampling import stratified_resample_data
    from aeon.datasets import load_classification
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    import eval_pyr
    sys.argv = [sys.argv[0], "--method", "interval", "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {r["dataset"] for r in csv.DictReader(open(out)) if r.get("accuracy")}
    gpu, host = torch.cuda.get_device_name(0), socket.gethostname()
    tag = f"interval_k{ea.iv_k}_{ea.iv_stats}"
    for e in json.loads(Path(args.datasets).read_text())["datasets"]:
        name = e["name"]
        if name in done:
            continue
        t0 = time.perf_counter()
        try:
            Xtr, ytr = load_classification(name, split="train", extract_path=args.data_dir)
            Xte, yte = load_classification(name, split="test", extract_path=args.data_dir)
            if args.resample > 0:
                Xtr, ytr, Xte, yte = stratified_resample_data(Xtr, ytr, Xte, yte, random_state=args.resample)
            Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)  # (n, 1, L)
            classes, ytr_i = np.unique(ytr, return_inverse=True)
            info = {}
            proba = eval_pyr.run_interval(Xtr, ytr_i, Xte, ea, info)
            pred = classes[np.asarray(proba).argmax(1)]
            row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": name,
                   "ucr_type": e["type"], "resample": args.resample, "n_train": len(ytr), "n_test": len(yte),
                   "series_length": Xtr.shape[-1], "n_classes": len(classes),
                   "accuracy": float(accuracy_score(yte, pred)),
                   "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                   "predict_time": round(info["tabpfn_time"], 3),
                   "total_time": round(time.perf_counter() - t0, 3), "ckpt": "official", "tag": tag,
                   "gpu_name": gpu, "host": host,
                   "notes": f"feature_time {info['feature_time']:.1f}s; {info['notes']}"}
            print(f"  {name:28s} acc={row['accuracy']:.4f}  {row['total_time']:7.1f}s", flush=True)
        except Exception as exc:  # one dataset dying must not cost the rest
            print(f"  {name:28s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            row = {**{k: "" for k in FIELDS}, "dataset": name, "ucr_type": e["type"],
                   "resample": args.resample, "tag": tag, "notes": f"FAILED {type(exc).__name__}: {exc}"[:300]}
            torch.cuda.empty_cache()
        append_row(out, row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
