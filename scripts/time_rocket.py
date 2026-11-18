"""RocketPFN feature construction time only: aeon CPU vs our GPU (rocket_gpu), same kernels.

Interpolation + 10 groups x 1000 kernels (no-norm), Raindrop split 1 train + test, as in
eval_pyr.run_rocketpfn. Also checks that the GPU features equal aeon's. One row per dataset
in results/time_rocket.csv.
    python scripts/time_rocket.py --datasets P12 P19 PN12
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tsfm.model.rocket_gpu import RocketGPU, interpolate_gpu  # noqa: E402

OUT = ROOT / "results" / "time_rocket.csv"


def data(ds: str):
    import eval_pyr
    if ds == "P12":
        from eval_raindrop_p12 import NPZ as path
    else:
        from eval_raindrop import npz_path
        path = npz_path(ds)
    d = np.load(path)
    X = d["X"]
    return eval_pyr.nan_pool(X[d["s1_train"]], 2048), eval_pyr.nan_pool(X[d["s1_test"]], 2048)


def main() -> int:
    from aeon.transformations.collection.convolution_based import Rocket
    import eval_pyr
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["P12", "P19", "PN12"])
    p.add_argument("--groups", type=int, default=10)
    p.add_argument("--kernels", type=int, default=1000)
    a = p.parse_args()
    nj = len(os.sched_getaffinity(0))
    gpu = torch.cuda.get_device_name(0)
    # warm-up: CUDA context + numba compile, not timed
    w = np.random.default_rng(0).normal(size=(8, 3, 32))
    RocketGPU(interpolate_gpu(w)).transform(Rocket(n_kernels=10, random_state=0).fit(w).kernels)
    Rocket(n_kernels=10, normalise=False, random_state=0, n_jobs=nj).fit_transform(w)
    for ds in a.datasets:
        Xtr, Xte = data(ds)
        n, (C, L) = len(Xtr) + len(Xte), Xtr.shape[1:]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        Itr, Ite = interpolate_gpu(Xtr), interpolate_gpu(Xte)
        torch.cuda.synchronize()
        tg_int = time.perf_counter() - t0
        G = [RocketGPU(Itr), RocketGPU(Ite)]
        Fg = []
        for g in range(a.groups):
            k = Rocket(n_kernels=a.kernels, random_state=g).fit(np.zeros((1, C, L))).kernels
            Fg.append((G[0].transform(k), G[1].transform(k)))
        tg = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        del G, Itr, Ite
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        Ptr, Pte = eval_pyr.interpolate(Xtr).astype(np.float64), eval_pyr.interpolate(Xte).astype(np.float64)
        tc_int = time.perf_counter() - t0
        Fc = []
        for g in range(a.groups):
            r = Rocket(n_kernels=a.kernels, normalise=False, random_state=g, n_jobs=nj)
            Fc.append((r.fit_transform(Ptr), r.transform(Pte)))
        tc = time.perf_counter() - t0
        same = all(np.array_equal(c, g) for pc, pg in zip(Fc, Fg) for c, g in zip(pc, pg))
        off = np.mean([np.mean(c != g) for pc, pg in zip(Fc, Fg) for c, g in zip(pc, pg)])
        print(f"{ds}: n {n} C {C} L {L} | CPU {tc:.1f}s (interp {tc_int:.1f}s, {nj} threads) | "
              f"GPU {tg:.2f}s (interp {tg_int:.2f}s, peak {peak:.2f} GB) | speed-up {tc / tg:.0f}x | "
              f"identical {same} (cells off {off:.1e})", flush=True)
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["timestamp", "dataset", "n", "C", "L", "groups", "kernels", "cpu_threads",
                             "cpu_s", "cpu_interp_s", "gpu_s", "gpu_interp_s", "speedup", "gpu_peak_gb",
                             "identical", "cells_off", "gpu", "host"])
            wr.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), ds, n, C, L, a.groups,
                         a.kernels, nj, round(tc, 2), round(tc_int, 2), round(tg, 3), round(tg_int, 3),
                         round(tc / tg, 1), round(peak, 2), same, off, gpu, socket.gethostname()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
