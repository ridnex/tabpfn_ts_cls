"""RocketPFN 1 group (1000 kernels, no-norm) feature time on CPU only, Raindrop split 1 train + test:
  filled_aeon  : linear interpolation + aeon Rocket (numba), = the CPU path of eval_pyr.run_rocketpfn
  masked_torch : no filling, our masked Rocket (src/tsfm/model/rocket_gpu.py) run on CPU (torch)
  filled_torch : interpolation + the same torch code unmasked (reference for the torch-vs-numba gap)
All on the same node and threads. One row per (dataset, variant) in results/time_rocket_cpu.csv.
    python scripts/time_rocket_cpu.py --datasets P12 P19
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tsfm.model.rocket_gpu import RocketGPU  # noqa: E402
from time_rocket import data  # noqa: E402

OUT = ROOT / "results" / "time_rocket_cpu.csv"


def main() -> int:
    from aeon.transformations.collection.convolution_based import Rocket
    import eval_pyr
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["P12", "P19"])
    p.add_argument("--kernels", type=int, default=1000)
    a = p.parse_args()
    nj = len(os.sched_getaffinity(0))
    torch.set_num_threads(nj)
    cpu = platform.processor() or open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": ")
    w = np.random.default_rng(0).normal(size=(8, 3, 32))  # warm-up (numba compile), not timed
    Rocket(n_kernels=10, normalise=False, random_state=0, n_jobs=nj).fit_transform(w)
    for ds in a.datasets:
        Xtr, Xte = data(ds)
        C, L = Xtr.shape[1:]
        k = Rocket(n_kernels=a.kernels, random_state=0).fit(np.zeros((1, C, L))).kernels
        res = {}
        t0 = time.perf_counter()
        Ptr, Pte = eval_pyr.interpolate(Xtr).astype(np.float64), eval_pyr.interpolate(Xte).astype(np.float64)
        ti = time.perf_counter() - t0
        r = Rocket(n_kernels=a.kernels, normalise=False, random_state=0, n_jobs=nj)
        r.fit_transform(Ptr), r.transform(Pte)
        res["filled_aeon"] = (time.perf_counter() - t0, ti)
        t0 = time.perf_counter()
        for X in (Xtr, Xte):
            RocketGPU(X, device="cpu", masked=True).transform(k)
        res["masked_torch"] = (time.perf_counter() - t0, 0.0)
        t0 = time.perf_counter()
        for X in (Ptr, Pte):
            RocketGPU(X, device="cpu").transform(k)
        res["filled_torch"] = (time.perf_counter() - t0 + ti, ti)
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["timestamp", "dataset", "variant", "seconds", "interp_s", "threads", "cpu", "host"])
            for v, (s, i) in res.items():
                print(f"{ds} {v:13s} {s:7.1f}s (interp {i:.1f}s, {nj} threads)", flush=True)
                wr.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), ds, v, round(s, 2),
                             round(i, 2), nj, cpu, socket.gethostname()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
