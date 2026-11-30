"""Is the predict-time growth from data size or from TabPFN-3's row chunk loop? Same data, chunk size changed.

    PYTHONPATH=src python scripts/profile_chunks.py [--sizes 10000]
P12 Raindrop split 1, our 256-8-1 table (static included), first member's classifier, 1 estimator, all columns.
TabPFN-3 runs Stages 0-2 (cell embedding -> row embedding) in row chunks of `inference_row_chunk_size`
(default 2048, train + test rows together); we set it per setting by wrapping TabPFNV3._stages_0_to_2.
Settings: default (2048, memory_saving auto) and, with memory_saving_mode=False so the row chunk is the only
change: no chunks (all rows at once), 2048, 512. Test rows past the 1199 real ones are repeats (rows never
attend to each other). Each cell: 1 warm-up + median of 5 calls, torch.cuda.synchronize around each.
-> results/profile_chunks.csv, results/profile_chunks.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_test_rows import ARGS, OUT, Grab, timed  # noqa: E402

SIZES = [1, 1000, 10000, 30000, 100000]
SETTINGS = [("default (2048, mem auto)", 2048, "auto"),
            ("no chunks", 10 ** 9, False),
            ("chunk 2048", 2048, False),
            ("chunk 512", 512, False)]
CHUNK = {"size": 2048, "used": set()}


def install():
    from tabpfn.architectures.tabpfn_v3 import TabPFNV3
    orig = TabPFNV3._stages_0_to_2

    def wrapped(self, *a, **k):
        self.inference_row_chunk_size = CHUNK["size"]
        out = orig(self, *a, **k)
        CHUNK["used"].add(self.inference_row_chunk_size)  # != size if TabPFN halved it after an OOM
        return out
    TabPFNV3._stages_0_to_2 = wrapped


def build():
    import eval_pyr
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import eval_pyr_args
    d = np.load(npz_path("P12"))
    tr, te = d["s1_train"], d["s1_test"]
    X, y, S = d["X"], d["y"], d["static"]
    sys.argv = [sys.argv[0], "--dataset", "x"] + ARGS
    ea = eval_pyr_args(eval_pyr)
    ea.static = (S[tr], S[te]) if S.shape[1] else None
    Grab.first = {}
    orig = eval_pyr.tabpfn
    eval_pyr.tabpfn = lambda *a, **k: Grab(orig(*a, **k))
    try:
        eval_pyr.run_interval(X[tr], y[tr], X[te], ea, {})
    finally:
        eval_pyr.tabpfn = orig
    return Grab.first


def main() -> int:
    import argparse

    import pandas as pd
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default=",".join(map(str, SIZES)))
    sizes = [int(v) for v in p.parse_args().sizes.split(",")]
    import torch
    install()
    g = build()
    clf, Xtr, ytr, Xte = g["clf"], g["Xtr"], g["ytr"], g["Xte"]
    print(f"train {Xtr.shape}, test {Xte.shape}, n_estimators {clf.n_estimators_}, fit_mode {clf.fit_mode}", flush=True)
    rows, gpu = [], torch.cuda.get_device_name(0)
    for name, chunk, mem in SETTINGS:
        CHUNK["size"] = chunk
        clf.memory_saving_mode = mem
        clf.fit(Xtr, ytr)  # the engine reads memory_saving_mode at fit
        for n in sizes:
            Xn = np.resize(Xte, (n, Xte.shape[1])) if n > len(Xte) else Xte[:n]
            CHUNK["used"] = set()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                med, mn = timed(lambda: clf.predict_proba(Xn))
                status = "ok" if CHUNK["used"] <= {chunk} else f"OOM -> chunk {sorted(CHUNK['used'])}"
            except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
                if "out of memory" not in str(e).lower():
                    raise
                med = mn = float("nan")
                status = "OOM"
                torch.cuda.empty_cache()
            peak = torch.cuda.max_memory_allocated() / 1e9
            n_rows = len(Xtr) + n
            loops = -(-n_rows // min(chunk, n_rows))
            rows.append(dict(setting=name, row_chunk=chunk if chunk < 10 ** 9 else "none", memory_saving=mem,
                             n_train=len(Xtr), n_test=n, chunk_loops=loops, predict_s=med, predict_min_s=mn,
                             ms_per_row=1000 * med / n, peak_gb=peak, status=status, gpu=gpu))
            print(f"{name:26s} n_test {n:6d}: {med:7.3f}s (min {mn:7.3f}s)  loops {loops:4d}  peak {peak:5.1f} GB  {status}",
                  flush=True)
            CHUNK["size"] = chunk  # undo any OOM halving for the next size
            pd.DataFrame(rows).to_csv(OUT / "profile_chunks.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for (name, *_), c in zip(SETTINGS, ("gray", "#1f77b4", "#2ca02c", "#d62728")):
        t = df[df.setting == name]
        ax.plot(t.n_test, t.predict_s, "o-", color=c, label=name)
    ax.set(xscale="log", xlabel="number of test rows", ylabel="seconds per predict call", ylim=(0, None),
           title="P12 (9,590 train rows): row chunk size")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "profile_chunks.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "profile_chunks.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
