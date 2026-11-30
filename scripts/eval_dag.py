"""Naive "time series -> random DAG -> table" features + TabPFN-3 (Raindrop P12 / P19 / PAM, 5 splits).

    python scripts/eval_dag.py --dataset P12 --split 1
    python scripts/eval_dag.py --dataset PAM --split 1 --roots 20 --dags 5 --feats 50 --members 5

Per member (own seed):
  - sample `dags` random DAGs (default 5), each `nodes` nodes (default 500) in topological order;
  - each DAG reads `roots` random cells (channel, time) of the series (default 20), the SAME cells for
    every patient; every cell gives 2 root nodes: value (z-scored with train stats, clipped to [-5, 5],
    missing = -10, a value that never occurs) and an is-observed flag (0/1). The label is NOT in the DAG;
  - non-root node = random activation(sum_k w_k * parent_k + b), 1-4 random earlier parents,
    standardized with train-row stats (no noise by default: features are deterministic);
  - `feats` random non-root nodes per DAG (default 50) are the output columns (same for every patient)
    -> one row per patient: dags * feats columns (+ static) -> TabPFN-3 (1 estimator, all features).
Members' probabilities are averaged. Rows for 1 member and for all members are both written.
Time grid: P12 = hourly bins 0-47 h (mean of the observations in the hour, from the observation clock),
P19 = its hourly slots (60), PAM = its 600 steps.
Results -> results/dag_raindrop.csv (accuracy + AUROC/AUPRC or macro F1 + per-stage and end-to-end time).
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
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "dag_raindrop.csv"
FIELDS = ["timestamp", "dataset", "method", "split", "members", "auroc", "auprc", "accuracy", "precision",
          "recall", "f1", "n_train", "n_test", "n_features", "load_time", "dag_time", "tabpfn_time",
          "total_time", "gpu", "host", "notes"]


def load(ds: str, split: int):
    """Raw series on a time grid (n, V, T) with NaN = missing, labels, static, train/test indices."""
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import NPZ, obs_times
    d = np.load(NPZ if ds == "P12" else npz_path(ds))
    X, y, S = d["X"], d["y"], d["static"]
    tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
    if ds == "P12":  # 215 irregular observation slots -> 48 hourly bins (cells mean the same hour for all)
        t = obs_times("P12")  # (n, 215) hours, NaN after the stay
        b = np.floor(np.nan_to_num(t, nan=-1)).astype(int)
        b[b > 47] = 47  # 48 h exactly -> last bin
        oh = (b[:, :, None] == np.arange(48)[None, None, :]).astype(np.float32)  # (n, 215, 48) slot -> hour
        obs = np.isfinite(X)
        s = np.matmul(np.where(obs, X, 0).astype(np.float32), oh)  # (n, V, 48) sum per hour
        cnt = np.matmul(obs.astype(np.float32), oh)
        X = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return X.astype(np.float32), y.astype(int), S.astype(np.float32), tr, te


ACTS = ["tanh", "relu", "sin", "square", "identity", "abs", "sigmoid", "step"]


def act(name, z):
    import torch
    return {"tanh": torch.tanh, "relu": torch.relu, "sin": torch.sin, "square": lambda v: v * v,
            "identity": lambda v: v, "abs": torch.abs, "sigmoid": torch.sigmoid,
            "step": lambda v: (v > 0).float()}[name](z)


def dag_features(Z, n_tr, rng, args, dev):
    """One random DAG on root matrix Z (n, 2*roots) torch -> (n, feats) numpy. Train rows = first n_tr."""
    import torch
    n, r = Z.shape
    N = args.nodes
    V = torch.empty((n, N), device=dev)
    V[:, :r] = Z
    for j in range(r, N):
        k = int(rng.integers(1, min(4, j) + 1))
        par = rng.choice(j, size=k, replace=False)
        w = torch.tensor(rng.normal(size=k) / np.sqrt(k), dtype=torch.float32, device=dev)
        z = V[:, par] @ w + float(rng.normal(scale=0.5))
        v = act(ACTS[rng.integers(len(ACTS))], z)
        if args.noise > 0:
            v = v + args.noise * torch.randn(n, device=dev)
        mu, sd = v[:n_tr].mean(), v[:n_tr].std()
        V[:, j] = (v - mu) / (sd + 1e-6) if sd > 1e-6 else v - mu  # keep the scale stable down the DAG
    out = rng.choice(np.arange(r, N), size=args.feats, replace=False)
    return V[:, out].cpu().numpy()


def roots_matrix(Xn, cells):
    """Xn (n, V, T) z-scored+clipped with NaN; cells (R, 2) -> (n, 2R): values (missing -10) + observed flags."""
    v = Xn[:, cells[:, 0], cells[:, 1]]
    obs = np.isfinite(v)
    return np.hstack([np.where(obs, v, -10.0), obs.astype(np.float32)]).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--roots", type=int, default=20, help="root cells (channel, time) per DAG")
    p.add_argument("--dags", type=int, default=5, help="DAGs per member (their columns side by side)")
    p.add_argument("--nodes", type=int, default=500)
    p.add_argument("--feats", type=int, default=50, help="output nodes per DAG")
    p.add_argument("--members", type=int, default=5, help="tables -> TabPFN each, probabilities averaged")
    p.add_argument("--no-mask", action="store_true", help="value roots only (no is-observed roots)")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--no-static", action="store_true")
    p.add_argument("--max-train", type=int, default=0, help="smoke test only: subsample train rows")
    p.add_argument("--tag", default="")
    p.add_argument("--cpu", action="store_true", help="smoke test only")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    import torch
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    import eval_pyr
    dev = "cpu" if args.cpu else "cuda"
    t_start = time.perf_counter()
    X, y, S, tr, te = load(args.dataset, args.split)
    if args.max_train and len(tr) > args.max_train:
        tr = np.random.default_rng(0).choice(tr, args.max_train, replace=False)
        te = te[:args.max_train // 4]
    Xtr, Xte = X[tr], X[te]
    mu = np.nanmean(Xtr, axis=(0, 2), keepdims=True)
    sd = np.nanstd(Xtr, axis=(0, 2), keepdims=True)
    mu, sd = np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 0, np.nan_to_num(sd), 1.0)
    Xn = np.clip((np.concatenate([Xtr, Xte]) - mu) / sd, -5, 5)  # NaN stays NaN; train rows first
    n_tr, (_, Vc, T) = len(tr), X.shape
    static = None if args.no_static or S.shape[1] == 0 else np.concatenate([S[tr], S[te]])
    load_time = time.perf_counter() - t_start

    name = f"dag_r{args.roots}_d{args.dags}_n{args.nodes}_f{args.feats}" + ("_nomask" if args.no_mask else "") \
        + (f"_noise{args.noise}" if args.noise else "") + (f"_{args.tag}" if args.tag else "")
    base = {"dataset": args.dataset, "split": args.split, "n_train": len(tr), "n_test": len(te),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "host": socket.gethostname()}
    n_cls = int(y.max()) + 1
    proba = np.zeros((len(te), n_cls))
    t_dag = t_pfn = 0.0
    obs_rate = []
    for m in range(args.members):
        rng = np.random.default_rng(100_000 * args.split + 1_000 * m + 7)
        t0 = time.perf_counter()
        cols = []
        for _ in range(args.dags):
            cells = np.stack([rng.integers(Vc, size=args.roots), rng.integers(T, size=args.roots)], 1)
            Z = roots_matrix(Xn, cells)
            obs_rate.append(Z[:, args.roots:].mean())
            if args.no_mask:
                Z = Z[:, :args.roots]
            cols.append(dag_features(torch.from_numpy(Z).to(dev), n_tr, rng, args, dev))
        F = np.hstack(cols + ([static] if static is not None else [])).astype(np.float32)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_dag += time.perf_counter() - t0
        t0 = time.perf_counter()
        if args.cpu:
            from tabpfn import TabPFNClassifier
            clf = TabPFNClassifier(device="cpu", n_estimators=1, ignore_pretraining_limits=True,
                                   random_state=m).fit(F[:n_tr], y[tr])
        else:
            clf = eval_pyr.tabpfn(m, all_features=True, n_estimators=1).fit(F[:n_tr], y[tr])
        proba += eval_pyr.predict_proba(clf, F[n_tr:])
        t_pfn += time.perf_counter() - t0
        print(f"  member {m}: cols {F.shape[1]} dag {t_dag:.1f}s tabpfn {t_pfn:.1f}s", flush=True)
        if m + 1 in (1, args.members):  # write the 1-member and the all-member result
            P = proba / (m + 1)
            yt, pred = y[te], P.argmax(1)
            row = dict(base, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       method=f"{name}_m{m + 1}", members=m + 1, n_features=F.shape[1],
                       accuracy=accuracy_score(yt, pred),
                       precision=precision_score(yt, pred, average="macro", zero_division=0),
                       recall=recall_score(yt, pred, average="macro", zero_division=0),
                       f1=f1_score(yt, pred, average="macro"),
                       load_time=round(load_time, 1), dag_time=round(t_dag, 1), tabpfn_time=round(t_pfn, 1),
                       total_time=round(time.perf_counter() - t_start, 1),
                       notes=f"grid {Vc}x{T}, roots observed {np.mean(obs_rate):.3f}, "
                             f"{'value only' if args.no_mask else 'value+mask'} roots, missing=-10, "
                             f"TabPFN-3 1 est all_features" + (" | SMOKE" if args.max_train or args.cpu else ""))
            if n_cls == 2:
                row.update(auroc=roc_auc_score(yt, P[:, 1]), auprc=average_precision_score(yt, P[:, 1]))
            out = Path(args.out)
            new = not out.exists()
            with open(out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[ok] {args.dataset} {row['method']} split {args.split} " +
                  " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
                  f" time {row['total_time']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
