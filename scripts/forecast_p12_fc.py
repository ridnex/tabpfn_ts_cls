"""P12 forecasting (global option: many short series), t-PatchGNN protocol, forecasting version
of the interval method (src/tsfm/model/intervals_fc.py). Data / split / metric as in
scripts/forecast_p12.py (history t < 24h, predict every observed (t, var) at t >= 24h,
MSE / MAE per variable then averaged, min-max space).

Methods:
  interval   one row per query (patient p, variable v, time t):
             [own-channel questions: the same K_own (window, stat) templates asked on v,
              level stats relative to base] + [K_oth questions on random channels, raw]
             + [t, h = t - 24, var one-hot, base, has_last, gap, hist mean, count,
                2nd..4th most recent values of v (relative to base) and their ages]
             -> value - base, base = LOCF (variable mean if v never observed).
             Weighted budget: K_own = K_oth by default (50% of questions on the target channel).
             Windows: half end at 24h ("now"). Context = --n-ctx train+val queries, equal share per
             variable; --members members (new questions + context sample each), averaged.
  tabpfn_ts  TabPFN-TS-style local baseline: per test patient, regress value on
             (t, sin/cos of hour-of-day of t, var one-hot) over its own history only;
             TabPFN-3 time-series checkpoint, median output; < 5 history points -> LOCF.

    python scripts/forecast_p12_fc.py --method interval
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
sys.path.insert(0, str(PROJ / "scripts"))
from forecast_p12 import (DT, HIST, N_VAR, TS_CKPT, grid, load, query_features,  # noqa: E402
                          regressor, score)

OUT = PROJ / "results/forecast"
FIELDS = ["timestamp", "method", "tag", "status", "mse", "mae", "n_ctx", "members", "k_own", "k_oth",
          "n_test_patients", "n_test_queries", "n_features", "feature_time", "tabpfn_time",
          "total_time", "gpu_name", "host", "notes"]
REC = 4  # most recent values of the query variable


def own_channel(X, tmpl, base):
    """(n, C, K) answers of the same window/stat templates on every channel, level stats - base."""
    from tsfm.model.intervals_fc import answer
    n, C, _ = X.shape
    out = np.empty((n, C, len(tmpl["ch"])), np.float32)
    for c in range(C):
        q = dict(tmpl, ch=np.full(len(tmpl["ch"]), c))
        out[:, c] = answer(X, q, ref=base)
    return out


def run_interval(split, hist, qry, test, QF, base_q, base_pv, args, info):
    from tsfm.model.intervals_fc import answer, last_obs, sample_questions
    n_pat = len(split)
    X = grid(hist, n_pat)
    L = X.shape[-1]
    rv, ra = last_obs(X, REC)  # (n, C, REC)
    p, v = qry["pid"], qry["var"]
    onehot = np.eye(N_VAR, dtype=np.float32)

    def rows(idx, own, oth):
        pp, vv = p[idx], v[idx]
        b = base_q[idx][:, None]
        rec = np.column_stack([rv[pp, vv, 1:] - b, ra[pp, vv, 1:] * DT])
        qf = QF[idx]  # t, one-hot, last, gap, mean, count
        extra = np.column_stack([qry["t"][idx] - HIST, base_q[idx], np.isfinite(qf[:, 1 + N_VAR])])
        return np.hstack([own[pp, vv], oth[pp], qf, extra, rec]).astype(np.float32)

    y = qry["val"][test]
    cache = OUT / "preds" / f"p12fc_interval{'_' + args.tag if args.tag else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    preds, tf, tp = [], 0.0, 0.0
    ctx_all = np.flatnonzero(split[p] < 2)
    by_var = [ctx_all[v[ctx_all] == c] for c in range(N_VAR)]
    for m in range(args.members):
        f = cache / f"member{m}.npz"
        if f.exists():
            preds.append(np.load(f)["pred"])
            print(f"  member {m}: cached", flush=True)
            continue
        rng = np.random.default_rng(args.seed * 1000 + m)
        t0 = time.perf_counter()
        tmpl = sample_questions(L, args.k_own, rng, anchor_frac=args.anchor_frac)
        own = own_channel(X, tmpl, base_pv)
        oth = answer(X, sample_questions(L, args.k_oth, rng, channels=range(N_VAR),
                                         anchor_frac=args.anchor_frac))
        per = args.n_ctx // N_VAR
        ctx = np.concatenate([rng.choice(c, min(per, len(c)), replace=False) for c in by_var if len(c)])
        Xc = rows(ctx, own, oth)
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        reg = regressor(args.seed * 1000 + m).fit(Xc, qry["val"][ctx] - base_q[ctx])
        pred = np.empty(len(test), np.float32)
        for a in range(0, len(test), args.test_chunk):
            idx = test[a:a + args.test_chunk]
            pred[a:a + args.test_chunk] = reg.predict(rows(idx, own, oth)) + base_q[idx]
            if a // args.test_chunk % 20 == 0:
                print(f"    {a + len(idx)}/{len(test)}  {time.perf_counter() - t0:.0f}s", flush=True)
        tp += time.perf_counter() - t0
        np.savez(f, pred=pred)
        preds.append(pred)
        sub = {k: val[test] for k, val in qry.items()}
        print(f"  member {m}: cols {Xc.shape[1]} ctx {len(Xc)} nan {np.isnan(Xc).mean():.3f}  "
              f"this MSE {score(sub, pred)[0] * 1e3:.3f}e-3  ensemble MSE {score(sub, np.mean(preds, 0))[0] * 1e3:.3f}e-3 "
              f"MAE {score(sub, np.mean(preds, 0))[1] * 1e2:.3f}e-2  feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
        info["n_features"] = Xc.shape[1]
    info.update(feature_time=tf, tabpfn_time=tp, notes=f"anchor={args.anchor_frac}")
    return np.mean(preds, 0)


def run_tabpfn_ts(hist, qry, test, fallback, args, info):
    from tabpfn import TabPFNRegressor
    model_path = TS_CKPT if Path(TS_CKPT).exists() else "auto"
    reg = TabPFNRegressor(device="cuda", random_state=args.seed, ignore_pretraining_limits=True,
                          model_path=model_path)
    eye = np.eye(N_VAR, dtype=np.float32)

    def feats(t, var):
        a = 2 * np.pi * t / 24
        return np.column_stack([t, np.sin(a), np.cos(a), eye[var]]).astype(np.float32)

    pred, pmean = fallback[test].copy(), fallback[test].copy()
    hp = np.argsort(hist["pid"], kind="stable")
    hb = np.searchsorted(hist["pid"][hp], np.arange(hist["pid"].max() + 2))
    pats = np.unique(qry["pid"][test])
    t0 = time.perf_counter()
    n_fb = 0
    for k, pt in enumerate(pats):
        h = hp[hb[pt]:hb[pt + 1]]
        q = test[qry["pid"][test] == pt]
        if len(h) < 5:
            n_fb += 1
            continue
        reg.fit(feats(hist["t"][h], hist["var"][h]), hist["val"][h])
        out = reg.predict(feats(qry["t"][q], qry["var"][q]), output_type="main")
        j = np.searchsorted(test, q)
        pred[j], pmean[j] = out["median"], out["mean"]
        if k % 200 == 0:
            print(f"  patient {k}/{len(pats)}  {time.perf_counter() - t0:.0f}s", flush=True)
    info["tabpfn_time"] = time.perf_counter() - t0
    sub = {kk: val[test] for kk, val in qry.items()}
    mse_m, mae_m = score(sub, pmean)
    info["notes"] = (f"ckpt={Path(model_path).name} output=median; mean-output MSE {mse_m * 1e3:.3f}e-3 "
                     f"MAE {mae_m * 1e2:.3f}e-2; LOCF fallback patients {n_fb}")
    return pred


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["interval", "tabpfn_ts"], required=True)
    ap.add_argument("--k-own", type=int, default=256)
    ap.add_argument("--k-oth", type=int, default=256)
    ap.add_argument("--anchor-frac", type=float, default=0.5)
    ap.add_argument("--n-ctx", type=int, default=16000)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--max-test-patients", type=int, default=0, help="smoke: e.g. 200")
    ap.add_argument("--test-chunk", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t_all = time.perf_counter()
    split, hist, qry = load()
    n_pat = len(split)
    test = np.flatnonzero(split[qry["pid"]] == 2)
    if args.max_test_patients:
        keep = np.flatnonzero(split == 2)[:args.max_test_patients]
        test = test[np.isin(qry["pid"][test], keep)]
    info = {"method": args.method, "tag": args.tag, "host": socket.gethostname(),
            "n_test_patients": len(np.unique(qry["pid"][test])), "n_test_queries": len(test)}
    if args.method == "interval":
        info.update(n_ctx=args.n_ctx, members=args.members, k_own=args.k_own, k_oth=args.k_oth)
    QF = query_features(hist, qry, n_pat)
    seen = split[qry["pid"]] < 2
    var_mean = (np.bincount(qry["var"][seen], qry["val"][seen], N_VAR)
                / np.maximum(np.bincount(qry["var"][seen], minlength=N_VAR), 1)).astype(np.float32)
    base_q = np.where(np.isnan(QF[:, 1 + N_VAR]), var_mean[qry["var"]], QF[:, 1 + N_VAR]).astype(np.float32)
    # Per (patient, variable) base = last history value, else variable mean.
    base_pv = np.tile(var_mean, (n_pat, 1))
    order = np.lexsort((hist["t"], hist["pid"]))
    base_pv[hist["pid"][order], hist["var"][order]] = hist["val"][order]
    try:
        import torch
        info["gpu_name"] = torch.cuda.get_device_name(0)
        if args.method == "interval":
            pred = run_interval(split, hist, qry, test, QF, base_q, base_pv, args, info)
        else:
            pred = run_tabpfn_ts(hist, qry, test, base_q, args, info)
        assert np.isfinite(pred).all(), "non-finite predictions"
        sub = {k: val[test] for k, val in qry.items()}
        info["mse"], info["mae"] = score(sub, pred)
        info["status"] = "ok"
        np.savez(OUT / "preds" / f"p12fc_{args.method}{'_' + args.tag if args.tag else ''}.npz", test=test, pred=pred)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        info["status"], info["notes"] = "error", f"{type(e).__name__}: {e}"[:300]
    info["total_time"] = time.perf_counter() - t_all
    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.joinpath("preds").mkdir(parents=True, exist_ok=True)
    path = OUT / "p12_fc.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: info.get(k, "") for k in FIELDS})
    print({k: info.get(k) for k in ["method", "status", "mse", "mae", "n_test_queries", "total_time"]}, flush=True)
    return 0 if info["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
