"""RocketPFN 1 group (1000 kernels, no-norm) feature time, Raindrop split 1 train + test, on one node:
  filled_aeon_cpu  : linear interpolation + aeon Rocket (numba, CPU)
  masked_numba_cpu : no filling, src/tsfm/model/rocket_masked_cpu.py (numba, CPU, aeon-style loop)
  masked_gpu       : no filling, src/tsfm/model/rocket_gpu.py on the node's GPU (+ equality check)
-> results/time_rocket_masked.csv
"""
from __future__ import annotations

import csv, os, socket, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tsfm.model.rocket_gpu import RocketGPU  # noqa: E402
from tsfm.model.rocket_masked_cpu import rocket_masked_cpu  # noqa: E402
from time_rocket import data  # noqa: E402

OUT = ROOT / "results" / "time_rocket_masked.csv"


def main() -> int:
    from aeon.transformations.collection.convolution_based import Rocket
    import eval_pyr
    nj = len(os.sched_getaffinity(0))
    gpu = torch.cuda.get_device_name(0)
    w = np.random.default_rng(0).normal(size=(8, 3, 32))  # warm-up: numba compile + CUDA context
    kw = Rocket(n_kernels=10, random_state=0).fit(w).kernels
    Rocket(n_kernels=10, normalise=False, random_state=0, n_jobs=nj).fit_transform(w)
    rocket_masked_cpu(w, kw)
    RocketGPU(w, masked=True).transform(kw)
    for ds in sys.argv[1:] or ["P12", "P19"]:
        Xtr, Xte = data(ds)
        C, L = Xtr.shape[1:]
        k = Rocket(n_kernels=1000, random_state=0).fit(np.zeros((1, C, L))).kernels
        res = {}
        t0 = time.perf_counter()
        Ptr, Pte = eval_pyr.interpolate(Xtr).astype(np.float64), eval_pyr.interpolate(Xte).astype(np.float64)
        r = Rocket(n_kernels=1000, normalise=False, random_state=0, n_jobs=nj)
        r.fit_transform(Ptr), r.transform(Pte)
        res["filled_aeon_cpu"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        Ftr, Fte = rocket_masked_cpu(Xtr, k), rocket_masked_cpu(Xte, k)
        res["masked_numba_cpu"] = time.perf_counter() - t0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        Gtr, Gte = RocketGPU(Xtr, masked=True).transform(k), RocketGPU(Xte, masked=True).transform(k)
        torch.cuda.synchronize()
        res["masked_gpu"] = time.perf_counter() - t0
        same = all(np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-4
                   for a, b in ((Ftr, Gtr), (Fte, Gte)))
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["timestamp", "dataset", "variant", "seconds", "threads", "cpu_equals_gpu", "gpu", "host"])
            for v, s in res.items():
                print(f"{ds} {v:17s} {s:7.2f}s  ({nj} CPU threads, cpu==gpu {same})", flush=True)
                wr.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), ds, v, round(s, 3), nj,
                             same, gpu, socket.gethostname()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
