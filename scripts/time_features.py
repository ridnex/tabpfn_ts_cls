"""Feature construction time only: CPU interval_features vs GPU IntervalGPU, same questions.

Fast setting by default (K=256, 8 members). Raindrop split 1 for P12 / P19 / PAM, plus Taxi.
Also checks the GPU answers equal the CPU ones. One row per (dataset, way) in results/time_features.csv.
    python scripts/time_features.py --datasets P12 P19 PAM Taxi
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tsfm.model.intervals import STATS, STATS_EXT, interval_features, sample_questions  # noqa: E402
from tsfm.model.intervals_gpu import IntervalGPU  # noqa: E402

OUT = ROOT / "results" / "time_features.csv"


def data(ds: str):
    import eval_pyr
    if ds == "Taxi":
        Xtr, _, Xte, _ = eval_pyr.load("Taxi")
    else:
        if ds == "P12":
            from eval_raindrop_p12 import NPZ as path
        else:
            from eval_raindrop import npz_path
            path = npz_path(ds)
        d = np.load(path)
        X, tr, te = d["X"], d["s1_train"], d["s1_test"]
        Xtr, Xte = X[tr], X[te]
    return eval_pyr.nan_pool(Xtr, 2048), eval_pyr.nan_pool(Xte, 2048)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["P12", "P19", "PAM", "Taxi"])
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--stats", choices=["base", "ext"], default="base")
    p.add_argument("--no-cpu", action="store_true", help="skip the CPU timing (only GPU)")
    a = p.parse_args()
    n_stats = len(STATS_EXT if a.stats == "ext" else STATS)
    gpu = torch.cuda.get_device_name(0)
    IntervalGPU(np.zeros((8, 2, 16), np.float32)).features(sample_questions(2, 16, 8, np.random.default_rng(0)))
    for ds in a.datasets:
        Xtr, Xte = data(ds)
        n, (C, L) = len(Xtr) + len(Xte), Xtr.shape[1:]
        qs = [sample_questions(C, L, a.k, np.random.default_rng(i), n_stats) for i in range(a.members)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        G = [IntervalGPU(Xtr), IntervalGPU(Xte)]
        Fg = [(G[0].features(q), G[1].features(q)) for q in qs]
        tg = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        del G
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tc, match = None, None
        if not a.no_cpu:
            t0 = time.perf_counter()
            Fc = [(interval_features(Xtr, q), interval_features(Xte, q)) for q in qs]
            tc = time.perf_counter() - t0
            match = all(np.allclose(c, g, rtol=1e-5, atol=1e-5, equal_nan=True)
                        for pc, pg in zip(Fc, Fg) for c, g in zip(pc, pg))
        msg = f"{ds}: n {n} C {C} L {L} | GPU {tg:.2f}s (peak {peak:.2f} GB)"
        if tc is not None:
            msg += f" | CPU {tc:.1f}s | speed-up {tc / tg:.0f}x | same answers {match}"
        print(msg, flush=True)
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "dataset", "n", "C", "L", "k", "members", "stats", "cpu_s",
                            "gpu_s", "speedup", "gpu_peak_gb", "same", "gpu", "host"])
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), ds, n, C, L, a.k,
                        a.members, a.stats, None if tc is None else round(tc, 2), round(tg, 3),
                        None if tc is None else round(tc / tg, 1), round(peak, 2), match, gpu,
                        socket.gethostname()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
