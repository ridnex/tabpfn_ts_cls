"""P19 and PAM on the Raindrop protocol (5 official splits), same setup as eval_raindrop_p12.py.

    python scripts/eval_raindrop.py --dataset P19 --prep
    python scripts/eval_raindrop.py --dataset PAM --method interval --split 1 --iv-k 1024

Data: Raindrop's figshare P19data / PAMAP2data under data/raindrop_<ds>/raw (0 = not measured).
- P19: 38,803 patients, 34 variables x 60 hourly slots (after `length` = padding), 6 static
  features appended as columns; label = sepsis. Metrics AUROC / AUPRC.
- PAM: 5,333 segments, 17 sensors x 600 steps (60% of observations removed by Raindrop),
  no static; 8 activities. Metrics accuracy / macro precision / recall / F1.
Train rows are the TabPFN context; val unused (no tuning).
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

ROOT = Path(__file__).resolve().parents[1]
if "--iv-v1" in sys.argv:  # TabPFN v1 (patched for new torch/sklearn) shadows the installed TabPFN-3
    sys.path.insert(0, str(ROOT / "third_party_v1"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_raindrop_p12 import drop_sensors, eval_pyr_args, last_hours, obs_times, run_flat, safe_load  # noqa: E402

CFG = {
    "P19": dict(raw="raindrop_p19/raw/P19data", pt="PT_dict_list_6.npy", out="arr_outcomes_6.npy",
                split="phy19_split{k}_new.npy"),
    "PAM": dict(raw="raindrop_pam/raw/PAMAP2data", pt="PTdict_list.npy", out="arr_outcomes.npy",
                split="PAMAP2_split_{k}.npy"),
}


def npz_path(ds: str) -> Path:
    if ds == "PN12":  # PhysioNet12 set-a, scripts/prep_physionet12.py (5 stratified random 80/10/10)
        return ROOT / "data" / "physionet2012" / "pn12.npz"
    icu = {  # 48 h in-hospital mortality; scripts/prep_{mimic3,mimic4,eicu}.py (5 stratified group 80/10/10)
        "MIMIC3": "mimic3/mimic3_ihm.npz", "MIMIC4": "mimic4/mimic4_ihm.npz", "EICU": "eicu/eicu_ihm.npz",
        "MIMIC3K": "mimic3/mimic3_kedgn.npz",  # KEDGN / DBGL data: scripts/prep_mimic3_kedgn.py (1 fixed split)
        "MIMIC4V": "mimic4/mimic4_ivpvae.npz", "EICUV": "eicu/eicu_ivpvae.npz",
        "W3": "w3/w3.npz", "TS2C": "timesen2crop/ts2c.npz", "TS2CF": "timesen2crop/ts2c_full.npz", "KGS": "kgs/kgs.npz", "BBZ": "backblaze/bbz.npz"}  # non-health: prep_{w3,ts2c,kgs}.py; IVP-VAE / GSNF: prep_ivpvae.py
    if ds in icu:
        return ROOT / "data" / icu[ds]
    return ROOT / "data" / f"raindrop_{ds.lower()}" / f"{ds.lower()}_raindrop.npz"


def prep(ds: str) -> None:
    c = CFG[ds]
    raw = ROOT / "data" / c["raw"]
    P = safe_load(raw / "processed_data" / c["pt"])
    y = safe_load(raw / "processed_data" / c["out"])[:, -1].astype(int)
    if ds == "P19":
        X = np.stack([d["arr"].T for d in P]).astype(np.float32)  # (n, 34, 60)
        lengths = np.array([d["length"] for d in P])
        S = np.array([d["extended_static"] for d in P], dtype=np.float32)
    else:
        X = np.asarray(P, dtype=np.float32).transpose(0, 2, 1)  # (n, 17, 600)
        lengths = np.full(len(X), X.shape[-1])
        S = np.zeros((len(X), 0), np.float32)
    X[X == 0] = np.nan  # Raindrop: 0 = not measured
    pad = np.arange(X.shape[-1])[None, :] >= lengths[:, None]
    X = np.where(pad[:, None, :], np.nan, X)
    splits = {}
    for k in range(1, 6):
        tr, va, te = safe_load(raw / "splits" / c["split"].format(k=k))
        splits[f"s{k}_train"], splits[f"s{k}_val"], splits[f"s{k}_test"] = map(np.asarray, (tr, va, te))
    np.savez_compressed(npz_path(ds), X=X, y=y, static=S, **splits)
    print(f"{ds}: X {X.shape} missing {np.isnan(X).mean():.3f} classes {np.bincount(y)} static {S.shape} "
          f"split1 {[len(splits[f's1_{p}']) for p in ('train', 'val', 'test')]}")


def drop_obs(Xte, ratio: float, seed: int):
    """Hide a random share of the observed time steps of every TEST series (all channels at once, train untouched);
    floor(ratio * n_observed) steps -> NaN. Same draw for every method; nested over ratios (seed = split)."""
    if ratio <= 0:
        return Xte
    obs = np.isfinite(Xte).any(1)
    u = np.where(obs, np.random.default_rng(seed).random(obs.shape), np.inf)
    rank = u.argsort(1).argsort(1)
    hide = rank < np.floor(ratio * obs.sum(1) + 1e-9)[:, None]
    return np.where(hide[:, None, :], np.nan, Xte).astype(Xte.dtype)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(CFG) + ["PN12", "MIMIC3", "MIMIC3K", "MIMIC4", "EICU", "MIMIC4V", "EICUV", "W3", "TS2C", "TS2CF", "KGS", "BBZ"], required=True)
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["interval", "rocketpfn", "flat"])
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--no-static", action="store_true", help="drop the static columns (age, gender, ...)")
    p.add_argument("--drop-ratio", type=float, default=0.0,
                   help="Raindrop fixed leave-sensors-out on val/test (0.1..0.5); removed sensors = NaN")
    p.add_argument("--drop-mode", choices=["ranked", "random"], default="ranked",
                   help="ranked = Raindrop IG density ranking; random = KEDGN/DBGL uniform fixed set (seed = split)")
    p.add_argument("--full-train", action="store_true",
                   help="use s{split}_trainfull (all train rows) instead of s{split}_train (e.g. BBZ 30k cut)")
    p.add_argument("--drop-obs", type=float, default=0.0,
                   help="hide this share of the observed time steps of each test series (1-channel data, e.g. KGS)")
    p.add_argument("--last-hours", type=float, default=0.0,
                   help="new-patient test: test patients keep only their last N hours (train untouched)")
    p.add_argument("--matched", action="store_true",
                   help="with --last-frac: cut the train (context) records the same way (matched context)")
    p.add_argument("--last-frac", type=float, default=0.0,
                   help="short-record test (no clock, e.g. PAM): test records keep only the last fraction of the "
                        "L steps, counted back from their own last observation (train untouched)")
    p.add_argument("--split-file", default="",
                   help="npz with s{k}_train / s{k}_test row indices instead of the npz's own splits "
                        "(e.g. data/raindrop_p12/p12_gsnf_splits.npz); results -> results/<style>split_<ds>.csv")
    args, rest = p.parse_known_args()
    if args.prep:
        prep(args.dataset)
        return 0

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    import eval_pyr
    sys.argv = [sys.argv[0], "--method", args.method, "--dataset", "x"] + rest
    ea = eval_pyr_args(eval_pyr)
    eval_pyr.STUDENT = ea.student  # --student <ckpt>: distilled hybrid instead of TabPFN-3
    eval_pyr.NO_SHUFFLE = ea.no_feature_shuffle
    name = args.method + (f"_{args.tag}" if args.tag else "")
    d = np.load(npz_path(args.dataset))
    sp = np.load(args.split_file) if args.split_file else d
    tr, te = sp[f"s{args.split}_train{'full' if args.full_train else ''}"], sp[f"s{args.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    if ea.max_train and len(tr) > ea.max_train:  # context-size test: stratified subsample of train rows
        from sklearn.model_selection import train_test_split
        tr, _ = train_test_split(tr, train_size=ea.max_train, stratify=y[tr], random_state=0)
    ea.static = (S[tr], S[te]) if S.shape[1] and not args.no_static else None
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "split": args.split, "n_train": len(tr), "n_test": len(te),
           "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname()}
    t0 = time.perf_counter()
    run = {"interval": eval_pyr.run_interval, "rocketpfn": eval_pyr.run_rocketpfn, "flat": run_flat}[args.method]
    Xte, gone = drop_sensors(X[te], args.dataset, args.drop_ratio, args.drop_mode, args.split)  # val unused (no model selection)
    Xte = drop_obs(Xte, args.drop_obs, args.split)
    Xte, kept = last_hours(Xte, te, args.dataset, args.last_hours)
    def cut_last(A, frac):  # slot index as the clock: keep slots t > own last observed slot - frac * L
        L = A.shape[-1]
        obs = np.isfinite(A).any(1)
        end = (L - 1 - obs[:, ::-1].argmax(1))[:, None]
        keep = np.arange(L)[None] > end - frac * L
        return np.where(keep[:, None, :], A, np.nan), float((obs & keep).sum(1).mean())
    Xtr = X[tr]
    if args.last_frac > 0:
        Xte, kept = cut_last(Xte, args.last_frac)
        if args.matched:  # matched context: train records cut the same way (possible: nothing is trained)
            Xtr, _ = cut_last(Xtr, args.last_frac)
    if ea.iv_hours_p > 0:  # patient clock (hours) for the "window in hours" choice; PAM: none (slot index)
        ea.times = (obs_times(args.dataset)[tr], obs_times(args.dataset)[te]) if args.dataset in ("P12", "P19") else None
    proba = np.asarray(run(Xtr, y[tr], Xte, ea, row))
    if args.last_hours > 0:
        row["notes"] = f"{row.get('notes', '')} | last_hours={args.last_hours} test only, mean slots kept {kept:.1f}"
    if args.last_frac > 0:
        row["notes"] = (f"{row.get('notes', '')} | last_frac={args.last_frac} "
                        f"{'train+test (matched)' if args.matched else 'test only'}, mean observed slots kept {kept:.1f}")
    if args.drop_obs > 0:
        row["notes"] = (f"{row.get('notes', '')} | drop_obs={args.drop_obs} test only, test missing "
                        f"{np.isnan(X[te]).mean():.3f} -> {np.isnan(Xte).mean():.3f}")
    if gone:
        row["notes"] = f"{row.get('notes', '')} | drop_ratio={args.drop_ratio} {args.drop_mode} fixed sensors {gone}"
    yt, pred = y[te], proba.argmax(1)
    if proba.shape[1] == 2:  # binary (P19, PN12): AUROC / AUPRC
        row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
    row.update(accuracy=accuracy_score(yt, pred),
               precision=precision_score(yt, pred, average="macro", zero_division=0),
               recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"),
               total_time=round(time.perf_counter() - t0, 1))
    sty = Path(args.split_file).stem.split("_")[1] if args.split_file else ""  # <ds>_<style>_splits.npz
    out = ROOT / "results" / (f"{sty}split_{args.dataset.lower()}.csv" if args.split_file
                              else f"raindrop_{args.dataset.lower()}.csv")
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "split", "auroc", "auprc", "accuracy",
                                          "precision", "recall", "f1", "n_train", "n_test", "n_features",
                                          "total_time", "gpu", "host", "notes"], extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {args.dataset} {name} split {args.split} " +
          " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
          f" time {row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
