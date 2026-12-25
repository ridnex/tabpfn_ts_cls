"""Small-train subsets shared by every method (eval_prior.py, eval_sample.py, mtm_sample.py).

Stratified random share of the train rows: each class cut to the same share (at least 2 rows), no repeats.
Seed = 1000 * split + 10 * draw + round(100 * frac), so every method sees the same patients."""
import numpy as np

FRACS = (0.05, 0.1, 0.25, 0.5)
DRAWS = 3


def stratified_subset(y, frac, rng):
    idx = [rng.choice(np.flatnonzero(y == c), max(2, round(frac * (y == c).sum())), replace=False)
           for c in np.unique(y)]
    return np.sort(np.concatenate(idx))


def train_subset(ytr, split, frac, draw):
    """Positions into the split's train array (all of them for frac >= 1)."""
    if frac >= 1:
        return np.arange(len(ytr))
    return stratified_subset(ytr, frac, np.random.default_rng(1000 * split + 10 * draw + round(100 * frac)))
