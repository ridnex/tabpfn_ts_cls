"""Evaluate a finetuned checkpoint on the 92-dataset UCR pool (resample 0).

One forward pass per dataset: 1 estimator, no ensemble, no feature shuffling,
the same path the model was trained with. Rows are appended per dataset, so a
walltime kill only loses the dataset in flight and a resubmit resumes.

    python scripts/eval_ucr.py --ckpt runs/phaseB/best.pt --tag phaseB
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from tsfm.model.tspfn import TSPFNClassifier, load_finetuned, load_tspfn

ROOT = Path(__file__).resolve().parents[1]
TABPFN_REPO = Path("/ibex/user/zharkyy/TabPFN")  # dataset list + local .ts cache

FIELDS = [
    "timestamp", "dataset", "ucr_type", "resample", "n_train", "n_test",
    "series_length", "n_classes", "accuracy", "balanced_accuracy",
    "predict_time", "total_time", "ckpt", "tag", "gpu_name", "host", "notes",
    "temporal_gates",
]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fields = FIELDS
    if not new:
        with path.open(newline="") as f:
            fields = next(csv.reader(f))
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/phaseB/best.pt")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--tag", default="phaseB")
    p.add_argument("--datasets", default=str(TABPFN_REPO / "configs" / "ucr92.json"))
    p.add_argument("--data-dir", default=str(TABPFN_REPO / "data" / "ucr"))
    p.add_argument("--resample", type=int, default=0)
    p.add_argument("--n-estimators", type=int, default=1,
                   help=">1 averages time-safe views (shifts/scalings), never feature shuffles")
    p.add_argument("--member-seeds", action="store_true",
                   help="Stage 0: each estimator draws its own random filter bank")
    p.add_argument("--out", default=None)
    p.add_argument("--only", default=None)
    args = p.parse_args()

    from aeon.benchmarking.resampling import stratified_resample_data
    from aeon.datasets import load_classification

    out_path = Path(args.out) if args.out else ROOT / "results" / f"ucr_{args.tag}.csv"
    done = set()
    if out_path.exists():
        with out_path.open(newline="") as f:
            done = {(r["dataset"], int(r["resample"])) for r in csv.DictReader(f)
                    if r.get("accuracy") and not r.get("notes", "").startswith("FAILED")}
        print(f"[resume] {len(done)} datasets already done", flush=True)

    entries = json.loads(Path(args.datasets).read_text())["datasets"]
    if args.only:
        want = set(args.only.split(","))
        entries = [e for e in entries if e["name"] in want]
    entries = [e for e in entries if (e["name"], args.resample) not in done]

    ckpt = args.ckpt if Path(args.ckpt).is_absolute() else ROOT / args.ckpt
    if args.baseline and args.n_estimators != 1:
        raise ValueError("Baseline requires one estimator")
    model = load_tspfn(None) if args.baseline else load_finetuned(ckpt)
    clf = TSPFNClassifier(model, n_estimators=args.n_estimators, member_seeds=args.member_seeds)
    gates = json.dumps(model.temporal.gates.detach().cpu().tolist()) if model.temporal is not None else "[]"
    gpu = torch.cuda.get_device_name(0)
    host = socket.gethostname()
    print(f"[run] {len(entries)} datasets  ckpt={ckpt}  gpu={gpu}", flush=True)

    accs = []
    for e in entries:
        name = e["name"]
        try:
            Xtr, ytr = load_classification(name, split="train", extract_path=args.data_dir)
            Xte, yte = load_classification(name, split="test", extract_path=args.data_dir)
            if args.resample > 0:
                Xtr, ytr, Xte, yte = stratified_resample_data(
                    Xtr, ytr, Xte, yte, random_state=args.resample)
            # Univariate archive: (n, 1, L) -> (n, L)
            Xtr, Xte = np.asarray(Xtr)[:, 0, :], np.asarray(Xte)[:, 0, :]

            t0 = time.perf_counter()
            clf.fit(Xtr, ytr)
            t1 = time.perf_counter()
            y_hat = clf.predict(Xte)
            torch.cuda.synchronize()
            acc = accuracy_score(yte, y_hat)
            accs.append(acc)
            row = {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "dataset": name, "ucr_type": e["type"], "resample": args.resample,
                "n_train": len(ytr), "n_test": len(yte),
                "series_length": Xtr.shape[1], "n_classes": len(np.unique(ytr)),
                "accuracy": float(acc),
                "balanced_accuracy": float(balanced_accuracy_score(yte, y_hat)),
                "predict_time": round(time.perf_counter() - t1, 3),
                "total_time": round(time.perf_counter() - t0, 3),
                "ckpt": "pretrained" if args.baseline else str(ckpt), "tag": args.tag, "gpu_name": gpu, "host": host,
                "temporal_gates": gates,
                "notes": f"{args.n_estimators} estimator(s), "
                         + ("stage0 column+class shuffles" + (" + member seeds" if args.member_seeds else "")
                            if model.stage0 is not None
                            else "encoder, class shuffles" if model.encoder is not None
                            else "time-safe views, no feature shuffling"),
            }
            append_row(out_path, row)
            print(f"  {name:28s} acc={acc:.4f}  {row['total_time']:7.1f}s", flush=True)
        except Exception as exc:  # one dataset dying must not cost the rest
            print(f"  {name:28s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            append_row(out_path, {
                **{k: "" for k in FIELDS}, "dataset": name, "ucr_type": e["type"],
                "resample": args.resample, "tag": args.tag,
                "notes": f"FAILED {type(exc).__name__}: {exc}"[:300],
                "temporal_gates": gates,
            })
            torch.cuda.empty_cache()

    if accs:
        print(f"[done] {len(accs)} datasets  mean acc={np.mean(accs):.4f} -> {out_path}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
