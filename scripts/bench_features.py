"""Step 1 feature speed test (CPU, no Slurm): old interval_features vs IntervalPrefix.

Raindrop P12 / P19 split 1, K=256, 8 members, base stats, as in the 256-8-1 eval. Checks that both
give the same answers (NaN positions + max error per stat) and times: old per member and per stat,
new = one precompute (train + test) + one lookup per member.

    python scripts/bench_features.py --datasets P12,P19
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tsfm.model.intervals import STATS, IntervalPrefix, _stat, interval_features, sample_questions  # noqa: E402

NPZ = {"P12": ROOT / "data/raindrop_p12/p12_raindrop.npz", "P19": ROOT / "data/raindrop_p19/p19_raindrop.npz"}


def per_stat_time(X, q):
    """Old loop, timed per statistic."""
    tt = defaultdict(float)
    for c, a, b, s in zip(*q):
        t0 = time.perf_counter()
        _stat(X[:, c, a:b].astype(np.float64), STATS[s])
        tt[STATS[s]] += time.perf_counter() - t0
    return tt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="P12,P19")
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    a = p.parse_args()
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    for ds in a.datasets.split(","):
        d = np.load(NPZ[ds])
        X = d["X"]
        if X.shape[-1] > 2048:
            from eval_pyr import nan_pool
            X = nan_pool(X, 2048)
        parts = {"train": X[d["s1_train"]], "test": X[d["s1_test"]]}
        n, C, L = X.shape
        print(f"\n== {ds}: rows {n} channels {C} length {L}, K={a.k}, members={a.members}", flush=True)
        qs = [sample_questions(C, L, a.k, np.random.default_rng(i), len(STATS)) for i in range(a.members)]

        t0 = time.perf_counter()
        old = [{k: interval_features(Xp, q) for k, Xp in parts.items()} for q in qs]
        t_old = time.perf_counter() - t0

        t0 = time.perf_counter()
        pre = {k: IntervalPrefix(Xp) for k, Xp in parts.items()}
        t_pre = time.perf_counter() - t0
        t0 = time.perf_counter()
        new = [{k: pre[k].features(q) for k in parts} for q in qs]
        t_look = time.perf_counter() - t0

        # exactness per stat
        print(f"{'stat':>6} {'NaN same':>8} {'max abs err':>12} {'max rel err':>12}")
        ok = True
        for si, nm in enumerate(STATS):
            nan_same, abs_e, rel_e = True, 0.0, 0.0
            for q, o, w in zip(qs, old, new):
                j = q[3] == si
                for k in parts:
                    A, B = o[k][:, j].astype(np.float64), w[k][:, j].astype(np.float64)
                    na, nb = np.isnan(A), np.isnan(B)
                    nan_same &= bool((na == nb).all())
                    f = ~na & ~nb
                    if f.any():
                        e = np.abs(A[f] - B[f])
                        abs_e = max(abs_e, e.max())
                        rel_e = max(rel_e, (e / np.maximum(np.abs(A[f]), 1e-3)).max())
            ok &= nan_same and rel_e < 1e-4
            print(f"{nm:>6} {str(nan_same):>8} {abs_e:12.2e} {rel_e:12.2e}")
        print(f"EXACT (NaN same, rel err < 1e-4): {ok}")

        tt = defaultdict(float)
        for q in qs:
            for Xp in parts.values():
                for nm, s in per_stat_time(Xp, q).items():
                    tt[nm] += s
        tot = sum(tt.values())
        print("old time per stat (8 members, train+test): "
              + ", ".join(f"{nm} {tt[nm]:.2f}s ({100 * tt[nm] / tot:.0f}%)" for nm in STATS))
        t_new = t_pre + t_look
        print(f"OLD total {t_old:.2f}s ({t_old / a.members:.2f}s/member)")
        print(f"NEW total {t_new:.2f}s = precompute {t_pre:.2f}s + lookups {t_look:.2f}s "
              f"({t_look / a.members:.3f}s/member)  -> speedup {t_old / t_new:.1f}x")


if __name__ == "__main__":
    main()
