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
    tr, te = d[f"s{args.split}_train"], d[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    ea.static = None if args.no_static else (S[tr], S[te])
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "split": args.split, "n_train": len(tr), "n_test": len(te),
           "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    t0 = time.perf_counter()
    run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn, "flat": run_flat}[args.method]
    proba = run(X[tr], y[tr], X[te], ea, row)
    row.update(auroc=roc_auc_score(y[te], proba[:, 1]), auprc=average_precision_score(y[te], proba[:, 1]),
               total_time=round(time.perf_counter() - t0, 1))
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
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
