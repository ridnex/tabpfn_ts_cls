"""P12 mortality on the Raindrop protocol (as reported by Raindrop, Warpformer, MTM, ...).

    python scripts/eval_raindrop_p12.py --prep
    python scripts/eval_raindrop_p12.py --method interval --split 1
    python scripts/eval_raindrop_p12.py --method rocketpfn --split 1

Data: Raindrop's figshare P12data (data/raindrop_p12/raw/P12data): 11,988 patients,
36 variables x 215 observation slots (0 = not measured, as in Raindrop's mask), 9 static
features (-1 = unknown), label = in-hospital death. Splits phy12_split{1..5}: 9590/1199/1199.
Train rows are the TabPFN context (val unused: no tuning); AUROC/AUPRC on test.
Static features are appended as columns for both methods (Raindrop/MTM also use them).

Methods reuse scripts/eval_pyr.py: interval (run_interval) and rocketpfn no-norm (run_rocketpfn).
"""
from __future__ import annotations

import argparse
import csv
import pickle
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--iv-v1" in sys.argv and str(ROOT / "third_party_v1") not in sys.path:  # TabPFN v1 shadows TabPFN-3
    sys.path.insert(0, str(ROOT / "third_party_v1"))
RAW = ROOT / "data" / "raindrop_p12" / "raw" / "P12data"
NPZ = ROOT / "data" / "raindrop_p12" / "p12_raindrop.npz"
OUT = ROOT / "results" / "raindrop_p12.csv"

_ALLOW = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
          ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list")}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):  # downloaded pickles: numpy arrays / dicts / lists only
        if (mod, name) in _ALLOW:
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


def safe_load(path: Path):
    with open(path, "rb") as f:
        v = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
        _, _, dtype = rd(f)
        if dtype.hasobject:
            return _SafeUnpickler(f).load()
        f.seek(0)
        return np.load(f)


def drop_sensors(Xte, ds: str, ratio: float, mode: str = "ranked", seed: int = 0):
    """Leave fixed sensors out of the evaluation sets (train untouched); removed sensors become NaN
    (not measured) instead of the value 0 used by Raindrop / KEDGN.
    mode 'ranked': Raindrop (code/Raindrop.py, feature_removal_level='set'), the first round(ratio * V)
    sensors of Raindrop's IG density ranking.
    mode 'random': KEDGN (NeurIPS 2024, Sec 5.2) / DBGL (arXiv 2604.11842), a uniformly random fixed set
    of round(ratio * V) sensors; one permutation per seed (= split), so the sets are nested over ratios."""
    if ratio <= 0:
        return Xte, []
    V = Xte.shape[1]
    if mode == "ranked":
        rank = safe_load(ROOT / "data" / "raindrop_density" / f"IG_density_scores_{ds}.npy")[:, 0].astype(int)
    elif mode == "random":
        rank = np.random.default_rng(seed).permutation(V)
    else:
        raise ValueError(mode)
    idx = rank[:round(ratio * V)]
    Xte = Xte.copy()
    Xte[:, idx, :] = np.nan
    return Xte, idx.tolist()


def obs_times(ds: str) -> np.ndarray:
    """(n, T) time stamp of every observation slot in HOURS (NaN after `length`), cached next to the npz.
    P12 raw times are minutes (0-2880), P19 hours; PAM has no clock (not supported)."""
    paths = {"P12": (ROOT / "data" / "raindrop_p12", RAW / "processed_data" / "PTdict_list.npy", 60.0),
             "P19": (ROOT / "data" / "raindrop_p19",
                     ROOT / "data" / "raindrop_p19" / "raw" / "P19data" / "processed_data" / "PT_dict_list_6.npy", 1.0)}
    if ds not in paths:
        raise ValueError(f"--last-hours needs time stamps: {ds} not supported")
    cache = paths[ds][0] / f"{ds.lower()}_times.npy"
    if cache.exists():
        return np.load(cache)
    P = safe_load(paths[ds][1])
    T = max(len(np.asarray(d["time"]).ravel()) for d in P)
    t = np.full((len(P), T), np.nan, np.float32)
    for i, d in enumerate(P):
        ti = np.asarray(d["time"], np.float32).ravel()[:d["length"]]
        t[i, :len(ti)] = ti / paths[ds][2]
    np.save(cache, t)
    return t


def last_hours(Xte, te_idx, ds: str, hours: float):
    """New-patient test: each TEST patient keeps only the observations of its last `hours` hours
    (time > own last observation time - hours); everything earlier becomes NaN, in place (slot
    positions unchanged). Train untouched. hours <= 0: no cut."""
    if hours <= 0:
        return Xte, 0.0
    t = obs_times(ds)[te_idx]
    end = np.nanmax(t, axis=1, keepdims=True)
    keep = t > end - hours  # NaN times (padding) -> False
    Xte = np.where(keep[:, None, :], Xte, np.nan)
    return Xte, float(keep.sum(1).mean())


def prep() -> None:
    P = safe_load(RAW / "processed_data" / "PTdict_list.npy")
    y = safe_load(RAW / "processed_data" / "arr_outcomes.npy")[:, -1].astype(int)
    X = np.stack([d["arr"].T for d in P]).astype(np.float32)  # (n, 36, 215)
    lengths = np.array([d["length"] for d in P])
    X[X == 0] = np.nan  # Raindrop: 0 = not measured
    pad = np.arange(X.shape[-1])[None, :] >= lengths[:, None]  # (n, 215) slots after the stay
    X = np.where(pad[:, None, :], np.nan, X)
    S = np.array([d["extended_static"] for d in P], dtype=np.float32)
    S[S == -1] = np.nan
    splits = {}
    for k in range(1, 6):
        tr, va, te = safe_load(RAW / "splits" / f"phy12_split{k}.npy")
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = map(np.asarray, (tr, va, te))
    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, X=X, y=y, static=S, **splits)
    print(f"X {X.shape} missing {np.isnan(X).mean():.3f} pos {y.mean():.3f} static {S.shape} "
          f"split1 {[len(splits[f's1_{p}']) for p in ('train', 'val', 'test')]}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["interval", "rocketpfn", "flat"])
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--no-static", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--drop-ratio", type=float, default=0.0,
                   help="Raindrop fixed leave-sensors-out on val/test (0.1..0.5); removed sensors = NaN")
    p.add_argument("--drop-mode", choices=["ranked", "random"], default="ranked",
                   help="ranked = Raindrop IG density ranking; random = KEDGN/DBGL uniform fixed set (seed = split)")
    p.add_argument("--last-hours", type=float, default=0.0,
                   help="new-patient test: test patients keep only their last N hours (train untouched)")
    p.add_argument("--split-file", default="",
                   help="npz with s{k}_train / s{k}_test row indices instead of the npz's own splits "
                        "(e.g. data/raindrop_p12/p12_gsnf_splits.npz); results -> results/<style>split_<ds>.csv")
    args, rest = p.parse_known_args()
    if args.prep:
        prep()
        return 0

    sys.path.insert(0, str(ROOT / "scripts"))
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    # Defaults of eval_pyr's own flags (iv-k, groups, rocket-no-norm, ...), overridable via `rest`.
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    eval_pyr.STUDENT = ea.student  # --student <ckpt>: distilled hybrid instead of TabPFN-3
    name = args.method + (f"_{args.tag}" if args.tag else "")
    d = np.load(NPZ)
    sp = np.load(args.split_file) if args.split_file else d
    tr, te = sp[f"s{args.split}_train"], sp[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ea.static = None if args.no_static else (S[tr], S[te])
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "split": args.split, "n_train": len(tr), "n_test": len(te),
           "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    t0 = time.perf_counter()
    run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn, "flat": run_flat}[args.method]
    Xte, gone = drop_sensors(X[te], "P12", args.drop_ratio, args.drop_mode, args.split)  # val unused (no model selection)
    Xte, kept = last_hours(Xte, te, "P12", args.last_hours)
    if ea.iv_hours_p > 0:  # patient clock (hours) for the "window in hours" choice; PAM: none (slot index)
        ea.times = (obs_times("P12")[tr], obs_times("P12")[te]) if "P12" in ("P12", "P19") else None
    proba = run(X[tr], y[tr], Xte, ea, row)
    if args.last_hours > 0:
        row["notes"] = f"{row.get('notes', '')} | last_hours={args.last_hours} test only, mean slots kept {kept:.1f}"
    if gone:
        row["notes"] = f"{row.get('notes', '')} | drop_ratio={args.drop_ratio} {args.drop_mode} fixed sensors {gone}"
    row.update(auroc=roc_auc_score(y[te], proba[:, 1]), auprc=average_precision_score(y[te], proba[:, 1]),
               total_time=round(time.perf_counter() - t0, 1))
    out = ROOT / "results" / f"{Path(args.split_file).stem.split('_')[1]}split_p12.csv" if args.split_file else OUT
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "split", "auroc", "auprc", "n_train",
                                          "n_test", "n_features", "total_time", "gpu", "host", "notes"],
                           extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {name} split {args.split} AUROC {row['auroc']:.4f} AUPRC {row['auprc']:.4f} "
          f"time {row['total_time']}s", flush=True)
    return 0


def run_flat(Xtr, ytr, Xte, ea, info):
    """Flat TabPFN as in time_raindrop.py: raw flattened series (no pooling), NaN kept, static appended."""
    import eval_pyr
    Ftr, Fte = eval_pyr.add_static(Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1), ea)
    info["n_features"] = Ftr.shape[1]
    return eval_pyr.predict_proba(eval_pyr.tabpfn(0).fit(Ftr, ytr), Fte)


def eval_pyr_args(eval_pyr):
    """Parse eval_pyr's argument defaults (plus overrides in sys.argv) without running it."""
    import argparse as ap
    captured = {}
    orig = ap.ArgumentParser.parse_args

    def grab(self, *a, **k):
        captured["ns"] = orig(self, *a, **k)
        raise SystemExit(0)
    ap.ArgumentParser.parse_args = grab
    try:
        eval_pyr.main()
    except SystemExit:
        pass
    finally:
        ap.ArgumentParser.parse_args = orig
    return captured["ns"]


if __name__ == "__main__":
    raise SystemExit(main())
