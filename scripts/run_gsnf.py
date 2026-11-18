"""Run the official GSNF code (third_party/GSNF, ICML 2026) on our setting + time it.

Data from scripts/prep_gsnf.py (Raindrop data + static + Raindrop split k). Config: the
reconstructed third_party/GSNF/config/default.json (the repo ships none); margin delta per dataset
from the paper's Table 3. GSNF = trained graph neural flow, model picked on validation
AUPRC, then a stacked head (gradient boosting on summary stats + linear model on the latent).
Seed = split number. One row per run in results/gsnf.csv: AUROC / AUPRC + time of data loading
(incl. its summary features), training epochs, final head fit, test prediction, total.
    python scripts/run_gsnf.py --dataset P12 --split 1 [--epochs 50]
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GSNF = ROOT / "third_party" / "GSNF"
sys.path.insert(0, str(GSNF))
OUT = ROOT / "results" / "gsnf.csv"
DELTA = {"PN12": 1e-6, "P12": 1e-5, "P19": 1e-5}  # paper Table 3 (manually selected delta)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DELTA), required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--root", default=None, help="data dir (default data/gsnf/<ds>/s<split>)")
    p.add_argument("--no-log", action="store_true", help="smoke test: do not write the csv")
    a = p.parse_args()

    import torch
    from training import engine
    from training.config import load_config

    T = {"load": 0.0, "head": 0.0, "collect": [], "epoch_ends": []}

    def timed(fn, key):
        def wrap(*args, **kw):
            t0 = time.perf_counter()
            out = fn(*args, **kw)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if key == "collect":
                T["collect"].append(dt)
            else:
                T[key] += dt
            return out
        return wrap

    device = torch.device(a.device)
    engine.PreparedSplit = timed(engine.PreparedSplit, "load")
    engine.Classifier.fit = timed(engine.Classifier.fit, "head")
    engine._collect = timed(engine._collect, "collect")
    sched_step = torch.optim.lr_scheduler.StepLR.step  # called once per epoch, at its end

    def step(self, *args, **kw):
        T["epoch_ends"].append(time.perf_counter())
        return sched_step(self, *args, **kw)
    torch.optim.lr_scheduler.StepLR.step = step

    config = load_config()
    config.seed = a.split
    config.itg_margin = DELTA[a.dataset]
    if a.epochs:
        config.epochs = a.epochs
    root = Path(a.root) if a.root else ROOT / "data" / "gsnf" / a.dataset / f"s{a.split}"
    device = torch.device(a.device)
    t0 = time.perf_counter()
    res = engine.run(config, root, device)
    total = time.perf_counter() - t0
    # _collect: train, validation (for the head), then test; test prediction = test collect + predict
    t_test = T["collect"][-1] if len(T["collect"]) == 3 else float("nan")
    ends = T["epoch_ends"]
    per_epoch = (ends[-1] - ends[0]) / (len(ends) - 1) if len(ends) > 1 else float("nan")
    t_train = total - T["load"] - T["head"] - sum(T["collect"])
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": a.dataset,
           "method": "gsnf" + (f"_{a.tag}" if a.tag else ""), "split": a.split,
           "auroc": res["test"]["auroc"], "auprc": res["test"]["auprc"], "epochs": config.epochs,
           "best_epoch": res["best_epoch"], "load_time": round(T["load"], 2),
           "train_time": round(t_train, 2), "epoch_time": round(per_epoch, 2),
           "head_time": round(T["head"] + sum(T["collect"][:2]), 2), "test_time": round(t_test, 2),
           "total_time": round(total, 2),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "host": socket.gethostname()}
    if a.no_log:
        print(row)
        return 0
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] GSNF {a.dataset} split {a.split}: AUROC {row['auroc']:.4f} AUPRC {row['auprc']:.4f} "
          f"best epoch {row['best_epoch']}/{config.epochs} | epoch {per_epoch:.1f}s train {t_train:.0f}s "
          f"head {row['head_time']}s test {t_test:.1f}s total {total:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
