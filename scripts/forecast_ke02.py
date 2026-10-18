"""KE02-01 gas well: forecast Total Massrate 24h ahead (forward split, train <= 2024, test 2025).

    python scripts/forecast_ke02.py --method last
    python scripts/forecast_ke02.py --method interval --mode MS   # all 8 series -> Massrate
    python scripts/forecast_ke02.py --method interval --mode S    # Massrate only -> Massrate

Data: /ibex/user/zharkyy/TabPFN/data/KE02-01_filtered.pq (7 sensors + Total Massrate, 10-min
cadence, exact duplicates dropped). Put on a full 10-min grid, NaN where nothing was recorded.
Forecast origin t = any recorded time whose value 24h later (t + 144 steps) is also recorded.
History = the 24h window ending at t (144 steps; NaN kept, gaps allowed).

Row = [interval features of the history window (K random (channel, window, stat), real points
only, NaN kept)] + [current value of each used channel] -> Massrate(t + 24h) - Massrate(t)
(residual on the last value, as in P12 forecasting); the last value is added back.
Context = the most recent --n-ctx origins whose target is <= 2024 (the well declines, old data
hurts); test = every origin in 2025. Metrics R2 / MAE / RMSE on 2025; `last` = persistence.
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
SRC = Path("/ibex/user/zharkyy/TabPFN/data/KE02-01_filtered.pq")
OUT = ROOT / "results" / "forecast" / "ke02.csv"
SENSORS = ["Choke", "DHP", "DHT", "FLP", "FLT", "FTHP", "FTHT"]
TARGET = "Total Massrate"
STEP = np.timedelta64(10, "m")
H = 144  # 24h of 10-min steps (history length and horizon)


def load():
    import pandas as pd
    d = pd.read_parquet(SRC).drop_duplicates().groupby("Datetime").mean().sort_index()
    t0 = d.index[0].to_datetime64()
    idx = ((d.index.values - t0) // STEP).astype(int)
    G = np.full((idx[-1] + 1, 8), np.nan, np.float32)  # columns: 7 sensors, Massrate last
    G[idx] = d[SENSORS + [TARGET]].to_numpy(np.float32)
    times = t0 + np.arange(len(G)) * STEP
    return G, times


def origins(G, times):
    ok = np.isfinite(G[:, -1])
    o = np.flatnonzero(ok[:-H] & ok[H:])
    o = o[o >= H - 1]
    tgt_year = times[o + H].astype("datetime64[Y]").astype(int) + 1970
    org_year = times[o].astype("datetime64[Y]").astype(int) + 1970
    return o[tgt_year <= 2024], o[org_year == 2025]


def windows(G, o, chans):
    """(n, C, 144) history ending at each origin (inclusive), NaN where unrecorded."""
    w = o[:, None] + np.arange(-H + 1, 1)[None, :]
    return np.ascontiguousarray(G[w][:, :, chans].transpose(0, 2, 1))


def metrics(y, p):
    err = p - y
    return dict(r2=1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2), mae=np.abs(err).mean(),
                rmse=np.sqrt((err ** 2).mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["last", "interval"], required=True)
    ap.add_argument("--mode", choices=["MS", "S"], default="MS")
    ap.add_argument("--iv-k", type=int, default=512)
    ap.add_argument("--n-ctx", type=int, default=10000)
    ap.add_argument("--test-chunk", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rolling", action="store_true",
                    help="refit context per 2025 month with data known before that month")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    G, times = load()
    tr, te = origins(G, times)
    y_te, last_te = G[te + H, -1], G[te, -1]
    name = "last" if args.method == "last" else f"interval_{args.mode}_k{args.iv_k}"
    name += "_roll" if args.rolling and args.method != "last" else ""
    name += f"_{args.tag}" if args.tag else ""
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": name,
           "n_test": len(te), "host": socket.gethostname()}
    print(f"[data] grid {G.shape} train origins {len(tr)} test origins (2025) {len(te)}", flush=True)
    t_all = time.perf_counter()
    if args.method == "last":
        pred = last_te
    else:
        import torch
        from forecast_p12 import regressor
        from tsfm.model.intervals import interval_features, sample_questions
        row["gpu"] = torch.cuda.get_device_name(0)
        chans = list(range(8)) if args.mode == "MS" else [7]
        q = sample_questions(len(chans), H, args.iv_k, np.random.default_rng(args.seed))

        def rows(o):
            return np.hstack([interval_features(windows(G, o, chans), q), G[o][:, chans]])

        # Fixed: one context (most recent before 2025). Rolling: per test month, the most recent
        # origins whose target is already known at the start of that month (incl. earlier 2025).
        allo = np.concatenate([tr, te])
        if args.rolling:
            month = times[te].astype("datetime64[M]")
            blocks = [(m, te[month == m]) for m in np.unique(month)]
        else:
            blocks = [(None, te)]
        pred = np.empty(len(te), np.float32)
        row.update(prep_s=0.0, fit_s=0.0, predict_s=0.0)
        for m, tb in blocks:
            if m is None:
                ctx = tr[-args.n_ctx:]
            else:
                known = allo[times[allo + H] < m.astype("datetime64[m]")]
                ctx = known[-args.n_ctx:]
            t0 = time.perf_counter()
            Xc = rows(ctx)
            Xt = np.concatenate([rows(tb[a:a + args.test_chunk]) for a in range(0, len(tb), args.test_chunk)])
            row["prep_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            reg = regressor(args.seed).fit(Xc, G[ctx + H, -1] - G[ctx, -1])
            row["fit_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            pb = np.concatenate([reg.predict(Xt[a:a + args.test_chunk])
                                 for a in range(0, len(Xt), args.test_chunk)])
            row["predict_s"] += time.perf_counter() - t0
            pred[np.searchsorted(te, tb)] = pb + G[tb, -1]
            print(f"[block] {m or 'fixed'}: test {len(tb)} ctx {len(ctx)} "
                  f"({times[ctx[0]]} .. {times[ctx[-1]]})", flush=True)
        row["n_ctx"], row["n_features"] = args.n_ctx, Xc.shape[1]
        for k in ("prep_s", "fit_s", "predict_s"):
            row[k] = round(row[k], 1)
    row.update(metrics(y_te, pred), total_s=round(time.perf_counter() - t_all, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT.parent / "preds" / f"ke02_{name}.npz", origin=te, pred=pred, y=y_te)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "method", "r2", "mae", "rmse", "n_ctx", "n_test",
                                          "n_features", "prep_s", "fit_s", "predict_s", "total_s", "gpu",
                                          "host"], extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ok] {name}: R2 {row['r2']:.4f} MAE {row['mae']:.1f} RMSE {row['rmse']:.1f} "
          f"time {row['total_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
