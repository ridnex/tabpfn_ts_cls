"""Irregular multivariate forecasting on PhysioNet 2012, t-PatchGNN protocol (ICML 2024).

Protocol (copied from github.com/usail-hkust/t-PatchGNN, lib/parse_datasets.py):
- their processed set-a/b/c (12,000 patients, 41 variables, raw time in hours);
- split: train_test_split(all, 0.8, random_state=42, shuffle) -> seen/test,
  train_test_split(seen, 0.75, random_state=42, shuffle=False) -> train/val;
- per-variable min-max over seen observations; history = t < 24h, predict every observed
  (t, variable) at t >= 24h;
- MSE / MAE in min-max space: mean per variable over all test queries, then over variables.

Every query is one table row: [history features of the patient] + [query features] -> value,
regressed with TabPFN-3 in context (no training). Methods:
  locf / mean   sanity baselines
  qonly         TabPFN on query features only (no history encoding)
  stage0        + our random filter features of the 0.1h-gridded history
  rocket        + aeon ROCKET features (no per-series normalisation)
  tabpfn_ts     TabPFN-TS style: one regression per test patient on its own history (t, var)

Usage:
  python scripts/forecast_p12.py --prep
  python scripts/forecast_p12.py --method stage0 --n-ctx 10000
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

PROJ = Path(__file__).resolve().parents[1]
DATA = PROJ / "data/p12_tpg"
OUT = PROJ / "results/forecast"
sys.path.insert(0, str(PROJ / "scripts"))
from eval_pyr import interpolate  # noqa: E402

N_VAR, HIST, DT = 41, 24.0, 0.1  # variables, history hours, grid step (hours)
TS_CKPT = "/ibex/user/zharkyy/tabpfn_models/tabpfn-v3-regressor-v3_20260506_timeseries.ckpt"
FIELDS = ["timestamp", "method", "tag", "status", "mse", "mae", "n_ctx", "n_test_patients",
          "n_test_queries", "n_features", "feature_time", "tabpfn_time", "total_time",
          "gpu_name", "host", "notes"]


# ----------------------------------------------------------------------------- data
def prep() -> None:
    import torch
    from sklearn import model_selection

    data = []
    for s in "abc":
        data += torch.load(DATA / f"processed/set-{s}_0.0.pt", map_location="cpu", weights_only=False)
    ids = np.arange(len(data))
    seen, test = model_selection.train_test_split(ids, train_size=0.8, random_state=42, shuffle=True)
    train, val = model_selection.train_test_split(seen, train_size=0.75, random_state=42, shuffle=False)
    split = np.zeros(len(data), np.int8)
    split[val], split[test] = 1, 2
    rows = {k: [] for k in ["pid", "t", "var", "val"]}
    for p, (_, tt, vals, mask) in enumerate(data):
        tt, vals, mask = tt.numpy(), vals.numpy(), mask.numpy().astype(bool)
        ti, vi = np.nonzero(mask)
        rows["pid"].append(np.full(len(ti), p, np.int32))
        rows["t"].append(tt[ti].astype(np.float32))
        rows["var"].append(vi.astype(np.int16))
        rows["val"].append(vals[ti, vi].astype(np.float32))
    obs = {k: np.concatenate(v) for k, v in rows.items()}
    in_seen = split[obs["pid"]] < 2
    lo = np.full(N_VAR, np.inf, np.float32)
    hi = np.full(N_VAR, -np.inf, np.float32)
    np.minimum.at(lo, obs["var"][in_seen], obs["val"][in_seen])
    np.maximum.at(hi, obs["var"][in_seen], obs["val"][in_seen])
    scale = hi - lo
    scale[scale == 0] = 1e-8
    obs["val"] = (obs["val"] - lo[obs["var"]]) / scale[obs["var"]]
    np.savez(DATA / "p12.npz", split=split, record_id=np.array([d[0] for d in data]), **obs)
    fut = obs["t"] >= HIST
    print(f"patients {len(data)}  train/val/test {np.bincount(split)}  obs {len(obs['t'])}  "
          f"history {np.sum(~fut)}  future {fut.sum()}  test queries {np.sum(fut & (split[obs['pid']] == 2))}")


def load():
    d = dict(np.load(DATA / "p12.npz"))
    fut = d["t"] >= HIST
    hist = {k: d[k][~fut] for k in ["pid", "t", "var", "val"]}
    qry = {k: d[k][fut] for k in ["pid", "t", "var", "val"]}
    return d["split"], hist, qry


def query_features(hist, qry, n_pat):
    """Per query: t, one-hot var, last observed value of var in history, hours since it,
    history mean and count of var (NaN when var never observed)."""
    last_v = np.full((n_pat, N_VAR), np.nan, np.float32)
    last_t = np.full((n_pat, N_VAR), np.nan, np.float32)
    order = np.lexsort((hist["t"], hist["pid"]))  # time-sorted: later writes win
    last_v[hist["pid"][order], hist["var"][order]] = hist["val"][order]
    last_t[hist["pid"][order], hist["var"][order]] = hist["t"][order]
    s = np.zeros((n_pat, N_VAR))
    c = np.zeros((n_pat, N_VAR))
    np.add.at(s, (hist["pid"], hist["var"]), hist["val"])
    np.add.at(c, (hist["pid"], hist["var"]), 1)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)
    p, v = qry["pid"], qry["var"]
    onehot = np.eye(N_VAR, dtype=np.float32)[v]
    return np.column_stack([qry["t"], onehot, last_v[p, v], qry["t"] - last_t[p, v],
                            mean[p, v], c[p, v]]).astype(np.float32)


def grid(hist, n_pat):
    """(n_pat, 41, 240) history on a 0.1h grid, NaN-mean per bin, NaN where unobserved."""
    L = int(HIST / DT)
    b = np.minimum((hist["t"] / DT).astype(int), L - 1)
    s = np.zeros((n_pat, N_VAR, L))
    c = np.zeros((n_pat, N_VAR, L))
    np.add.at(s, (hist["pid"], hist["var"], b), hist["val"])
    np.add.at(c, (hist["pid"], hist["var"], b), 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)


def score(qry, pred):
    """t-PatchGNN 'mean' reduce: average error per variable, then over variables seen."""
    v = qry["var"]
    cnt = np.bincount(v, minlength=N_VAR)
    ok = cnt > 0
    err = pred - qry["val"]
    mse = np.bincount(v, err ** 2, N_VAR)[ok] / cnt[ok]
    mae = np.bincount(v, np.abs(err), N_VAR)[ok] / cnt[ok]
    return float(mse.mean()), float(mae.mean())


# ----------------------------------------------------------------------------- history encoders
def feats_stage0(X, n_ctx_pat, args):
    """Random filters per variable (our train-free Stage 0), standardised on context patients."""
    import torch

    from tsfm.model.stage0 import Stage0

    Xi = interpolate(X)
    out = []
    with torch.no_grad():
        for c in range(N_VAR):
            bank = Stage0(n_random=args.s0_filters, n_trainable=0, kernel_size=9, max_log2_dilation=7,
                          tau=0.1, diff_frac=0.5, seed=c).to("cuda").eval()
            x = torch.from_numpy(Xi[:, c, :])[:, None, :].cuda()
            out.append(bank(x, n_ctx_pat).cpu().numpy()[:, 0])
    return np.concatenate(out, 1)


def feats_rocket(X, args):
    from aeon.transformations.collection.convolution_based import Rocket

    r = Rocket(n_kernels=args.kernels, normalise=False, random_state=0, n_jobs=args.n_jobs)
    return r.fit_transform(interpolate(X).astype(np.float64)).astype(np.float32)


# ----------------------------------------------------------------------------- TabPFN
def regressor(seed=0, model_path="auto", all_features=True):
    """TabPFN-3 regressor; `all_features` lifts the per-estimator feature cap so every member
    sees the query columns (last value etc.)."""
    import dataclasses

    from tabpfn import TabPFNRegressor
    kw = dict(device="cuda", random_state=seed, ignore_pretraining_limits=True, model_path=model_path)
    if not all_features:
        return TabPFNRegressor(**kw)
    probe = TabPFNRegressor(**kw)
    probe.fit(np.random.default_rng(0).normal(size=(20, 3)), np.arange(20.0))
    cfgs = [dataclasses.replace(c, max_features_per_estimator=100_000)
            for c in probe.inference_config_.PREPROCESS_TRANSFORMS]
    return TabPFNRegressor(**kw, inference_config={"PREPROCESS_TRANSFORMS": cfgs})


def predict(reg, X, chunk):
    # Test rows never attend to each other: chunking the test set is exact.
    return np.concatenate([reg.predict(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def run_table(H, QF, split, qry, test, base, args, info):
    """Rows = [H[pid], query features]; context = n_ctx queries of train+val patients
    (`--balance`: equal share per variable, as the metric weights variables equally).
    `--residual`: regress value - LOCF and add LOCF back."""
    rng = np.random.default_rng(args.seed)
    ctx = np.flatnonzero(split[qry["pid"]] < 2)
    if args.balance:
        per = args.n_ctx // N_VAR
        by_var = [ctx[qry["var"][ctx] == v] for v in range(N_VAR)]
        ctx = np.concatenate([rng.choice(c, min(per, len(c)), replace=False) for c in by_var if len(c)])
    else:
        ctx = rng.choice(ctx, min(args.n_ctx, len(ctx)), replace=False)
    off = base if args.residual else np.zeros_like(base)

    if args.qf == "min":  # replace, not add: only query time + sensor one-hot next to H
        QF = QF[:, :1 + N_VAR]

    def rows(idx):
        return QF[idx] if H is None else np.concatenate([H[qry["pid"][idx]], QF[idx]], 1)

    Xc = rows(ctx)
    info["n_features"] = Xc.shape[1]
    t0 = time.perf_counter()
    reg = regressor(args.seed).fit(Xc, qry["val"][ctx] - off[ctx])
    pred = np.empty(len(test), np.float32)
    for a in range(0, len(test), args.test_chunk):
        idx = test[a:a + args.test_chunk]
        pred[a:a + args.test_chunk] = reg.predict(rows(idx)) + off[idx]
        print(f"  {a + args.test_chunk}/{len(test)}  {time.perf_counter() - t0:.0f}s", flush=True)
    info["tabpfn_time"] = time.perf_counter() - t0
    return pred


def run_tabpfn_ts(hist, qry, test, fallback, args, info):
    """Per test patient: regress value on (t, one-hot var) over its own history only."""
    model_path = TS_CKPT if Path(TS_CKPT).exists() and not args.ts_default_ckpt else "auto"
    info["notes"] = f"ckpt={Path(model_path).name}"
    reg = regressor(args.seed, model_path=model_path, all_features=False)
    reg.n_estimators = args.ts_estimators
    eye = np.eye(N_VAR, dtype=np.float32)
    pred = fallback[test].copy()
    t0 = time.perf_counter()
    hp = np.argsort(hist["pid"], kind="stable")
    hb = np.searchsorted(hist["pid"][hp], np.arange(hist["pid"].max() + 2))
    pats = np.unique(qry["pid"][test])
    for k, p in enumerate(pats):
        h = hp[hb[p]:hb[p + 1]]
        if len(h) < 5:
            continue  # keep fallback
        q = test[qry["pid"][test] == p]
        Xh = np.column_stack([hist["t"][h], eye[hist["var"][h]]])
        Xq = np.column_stack([qry["t"][q], eye[qry["var"][q]]])
        reg.fit(Xh, hist["val"][h])
        pred[np.searchsorted(test, q)] = reg.predict(Xq)
        if k % 200 == 0:
            print(f"  patient {k}/{len(pats)}  {time.perf_counter() - t0:.0f}s", flush=True)
    info["tabpfn_time"] = time.perf_counter() - t0
    return pred


# ----------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true")
    p.add_argument("--method", choices=["locf", "mean", "qonly", "stage0", "rocket", "interval", "tabpfn_ts"])
    p.add_argument("--tag", default="")
    p.add_argument("--n-ctx", type=int, default=10000)
    p.add_argument("--max-test-patients", type=int, default=0, help="0 = all (smoke tests: e.g. 200)")
    p.add_argument("--test-chunk", type=int, default=5000)
    p.add_argument("--s0-filters", type=int, default=4, help="per variable; x4 stats x41 columns")
    p.add_argument("--kernels", type=int, default=250, help="ROCKET kernels (2 columns each)")
    p.add_argument("--iv-k", type=int, default=512, help="interval: random (var, window, stat) questions")
    p.add_argument("--ts-estimators", type=int, default=4)
    p.add_argument("--ts-default-ckpt", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--qf", choices=["full", "min"], default="full",
                   help="query columns: full = t, var, last value, gap, mean, count; min = t, var")
    p.add_argument("--residual", action="store_true", help="regress value - LOCF")
    p.add_argument("--balance", action="store_true", help="equal context rows per variable")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.prep:
        prep()
        return 0
    t_all = time.perf_counter()
    split, hist, qry = load()
    n_pat = len(split)
    test = np.flatnonzero(split[qry["pid"]] == 2)
    if args.max_test_patients:
        keep = np.flatnonzero(split == 2)[:args.max_test_patients]
        test = test[np.isin(qry["pid"][test], keep)]
    info = {"method": args.method, "tag": args.tag, "n_ctx": args.n_ctx,
            "notes": f"residual={args.residual} balance={args.balance} qf={args.qf}",
            "n_test_patients": len(np.unique(qry["pid"][test])), "n_test_queries": len(test),
            "host": socket.gethostname()}
    QF = query_features(hist, qry, n_pat)
    # Fallback / baselines: per-variable mean of seen future values; LOCF where available.
    seen = split[qry["pid"]] < 2
    var_mean = np.bincount(qry["var"][seen], qry["val"][seen], N_VAR) / np.maximum(
        np.bincount(qry["var"][seen], minlength=N_VAR), 1)
    base_mean = var_mean[qry["var"]].astype(np.float32)
    base_locf = np.where(np.isnan(QF[:, 1 + N_VAR]), base_mean, QF[:, 1 + N_VAR])
    try:
        if args.method in ("locf", "mean"):
            pred = (base_locf if args.method == "locf" else base_mean)[test]
        else:
            import torch
            info["gpu_name"] = torch.cuda.get_device_name(0)
            H = None
            if args.method == "interval":  # real-time windows on the 0.1h grid, NaN kept
                from tsfm.model.intervals import interval_features, sample_questions
                t0 = time.perf_counter()
                X = grid(hist, n_pat)
                H = interval_features(X, sample_questions(N_VAR, X.shape[-1], args.iv_k,
                                                          np.random.default_rng(args.seed)))
                info["feature_time"] = time.perf_counter() - t0
                print(f"history features {H.shape} in {info['feature_time']:.0f}s", flush=True)
            if args.method in ("stage0", "rocket"):
                t0 = time.perf_counter()
                X = grid(hist, n_pat)
                # Context patients first so Stage 0 standardises on them only.
                order = np.argsort(split >= 2, kind="stable")
                Ho = feats_stage0(X[order], int(np.sum(split < 2)), args) if args.method == "stage0" \
                    else feats_rocket(X, args)
                if args.method == "stage0":
                    H = np.empty_like(Ho)
                    H[order] = Ho
                else:
                    H = Ho
                info["feature_time"] = time.perf_counter() - t0
                print(f"history features {H.shape} in {info['feature_time']:.0f}s", flush=True)
            if args.method == "tabpfn_ts":
                pred = run_tabpfn_ts(hist, qry, test, base_locf, args, info)
            else:
                pred = run_table(H, QF, split, qry, test, base_locf, args, info)
        assert np.isfinite(pred).all(), "non-finite predictions"
        sub = {k: v[test] for k, v in qry.items()}
        info["mse"], info["mae"] = score(sub, pred)
        info["status"] = "ok"
        OUT.joinpath("preds").mkdir(parents=True, exist_ok=True)
        np.savez(OUT / f"preds/p12_{args.method}{'_' + args.tag if args.tag else ''}.npz",
                 test=test, pred=pred)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        info["status"], info["notes"] = "error", f"{type(e).__name__}: {e}"[:300]
    info["total_time"] = time.perf_counter() - t_all
    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "p12.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: info.get(k, "") for k in FIELDS})
    print({k: info.get(k) for k in ["method", "status", "mse", "mae", "n_test_queries", "total_time"]})
    return 0 if info["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
