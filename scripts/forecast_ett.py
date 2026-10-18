"""ETTh1 forecasting (local option: one long series), target OT, lookback 336, horizon 96.

Protocol (Informer / PatchTST data loader): train = first 12 months (8640 h), val = next 4,
test = next 4; StandardScaler fit on train; MSE / MAE on the scaled target over all
(origin, step) pairs. Test origins = every `--stride`-th of the 2785 standard test windows
(same subset for every method). Origin o = last lookback hour; targets o+1 .. o+96.

Methods:
  last / snaive / mean   persistence, seasonal naive (24 h), lookback mean
  interval               ours: one row per (origin, h) -> (OT(o+h) - OT(o)) / s, s = lookback std
                         columns: K random anchored questions (forecasting version,
                         src/tsfm/model/intervals_fc.py), OT lags, seasonal lags, h, calendar of o+h.
                         --mode S: OT only; --mode MS: all 7 channels, weighted budget
                         (--target-frac of questions on OT). Context = --n-ctx random rows whose
                         targets lie before the test period (train + val history). --members
                         members (new questions + context sample each), mean predictions averaged.
  tabpfn_ts              TabPFN-TS re-implementation (official package needs tabpfn>=9): per test
                         origin, regress OT on running index + calendar sin/cos + auto-seasonal
                         FFT sin/cos over the series' own history (<= 32768 h), median output.

    python scripts/forecast_ett.py --method interval --mode MS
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
CSV_IN = PROJ / "data/ett/ETTh1.csv"
OUT = PROJ / "results/forecast"
TS_CKPT = "/ibex/user/zharkyy/tabpfn_models/tabpfn-v3-regressor-v3_20260506_timeseries.ckpt"
SEQ, PRED = 336, 96
TRAIN_END, VAL_END, TEST_END = 8640, 8640 + 2880, 8640 + 5760
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
FIELDS = ["timestamp", "dataset", "method", "mode", "tag", "status", "mse", "mae", "n_origins",
          "n_rows", "n_ctx", "members", "iv_k", "n_features", "feature_time", "tabpfn_time",
          "total_time", "gpu_name", "host", "notes"]


def load():
    import pandas as pd
    d = pd.read_csv(CSV_IN)
    X = d.drop(columns="date").to_numpy(np.float64)[:TEST_END]
    mu, sd = X[:TRAIN_END].mean(0), X[:TRAIN_END].std(0)
    Z = ((X - mu) / sd).astype(np.float32)  # columns: HUFL HULL MUFL MULL LUFL LULL OT
    times = pd.to_datetime(d["date"]).to_numpy()[:TEST_END]
    return Z, times


def test_origins(stride):
    o = np.arange(VAL_END - 1, TEST_END - PRED)  # 2785 standard windows
    return o[::stride]


def lookback(Z, o, chans):
    """(n, C, SEQ) window ending at origin o (inclusive)."""
    w = o[:, None] + np.arange(-SEQ + 1, 1)[None, :]
    return np.ascontiguousarray(Z[w][:, :, chans].transpose(0, 2, 1))


def score(y, p):
    return float(np.mean((p - y) ** 2)), float(np.mean(np.abs(p - y)))


# ----------------------------------------------------------------------------- ours
def origin_feats(Z, o, chans, q):
    """Per-origin columns + reference level / scale of OT."""
    from tsfm.model.intervals_fc import answer
    W = lookback(Z, o, chans)
    last = W[:, :, -1]
    sc = np.maximum(W.std(2), 1e-3)
    F = answer(W, q, ref=last, scale=sc)
    ot = Z[:, -1]
    lags = (ot[o[:, None] - np.array(LAGS)[None, :]] - ot[o][:, None]) / sc[:, -1:]
    return np.hstack([F, last, sc, lags]).astype(np.float32), ot[o], sc[:, -1]


def row_feats(Z, times, o, h, base, s):
    """Per-(origin, h) columns: seasonal lags (relative), h, calendar of o + h."""
    ot = Z[:, -1]
    s24 = (ot[o + h - 24 * np.ceil(h / 24).astype(int)] - base) / s
    s168 = (ot[o + h - 168 * np.ceil(h / 168).astype(int)] - base) / s
    tt = times[o + h]
    hour = (tt.astype("datetime64[h]").astype(np.int64) % 24).astype(np.float32)
    dow = ((tt.astype("datetime64[D]").astype(np.int64) + 3) % 7).astype(np.float32)  # Mon = 0
    ang = 2 * np.pi * hour / 24
    return np.column_stack([s24, s168, h, hour, dow, np.sin(ang), np.cos(ang)]).astype(np.float32)


def run_interval(Z, times, te_o, args, info):
    from forecast_p12 import regressor
    from tsfm.model.intervals_fc import sample_questions

    chans = [6] if args.mode == "S" else list(range(7))
    weights = None if args.mode == "S" else [(1 - args.target_frac) / 6] * 6 + [args.target_frac]
    ctx_end = TRAIN_END if args.ctx_end == "train" else VAL_END
    ctx_o_all = np.arange(SEQ - 1, ctx_end - PRED)  # every target < ctx_end
    H = np.arange(1, PRED + 1)
    te_rows_o, te_rows_h = np.repeat(te_o, PRED), np.tile(H, len(te_o))
    y = Z[te_rows_o + te_rows_h, -1]
    cache = OUT / "preds" / f"ett_interval_{args.mode}{'_' + args.tag if args.tag else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    preds, tf, tp = [], 0.0, 0.0
    for m in range(args.members):
        f = cache / f"member{m}.npz"
        if f.exists():
            preds.append(np.load(f)["pred"])
            print(f"  member {m}: cached", flush=True)
            continue
        rng = np.random.default_rng(args.seed * 1000 + m)
        q = sample_questions(SEQ, args.iv_k, rng, channels=range(len(chans)), weights=weights,
                             anchor_frac=args.anchor_frac, stats=("mean", "std", "min", "max", "last", "slope"))
        pick = rng.choice(len(ctx_o_all) * PRED, min(args.n_ctx, len(ctx_o_all) * PRED), replace=False)
        co, ch = ctx_o_all[pick // PRED], pick % PRED + 1
        t0 = time.perf_counter()
        uo, inv = np.unique(co, return_inverse=True)
        Fo, base_u, s_u = origin_feats(Z, uo, chans, q)
        base, s = base_u[inv], s_u[inv]
        Xc = np.hstack([Fo[inv], row_feats(Z, times, co, ch, base, s)])
        yc = (Z[co + ch, -1] - base) / s
        Ft, bt_u, st_u = origin_feats(Z, te_o, chans, q)
        it = np.repeat(np.arange(len(te_o)), PRED)
        bt, st = bt_u[it], st_u[it]
        Xt = np.hstack([Ft[it], row_feats(Z, times, te_rows_o, te_rows_h, bt, st)])
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        reg = regressor(args.seed * 1000 + m).fit(Xc, yc)
        r = np.concatenate([reg.predict(Xt[a:a + args.test_chunk]) for a in range(0, len(Xt), args.test_chunk)])
        tp += time.perf_counter() - t0
        p = (bt + st * r).astype(np.float32)
        np.savez(f, pred=p)
        preds.append(p)
        mse, mae = score(y, np.mean(preds, 0))
        print(f"  member {m}: cols {Xc.shape[1]} ctx {len(Xc)} nan {np.isnan(Xc).mean():.3f} "
              f"this {score(y, p)[0]:.4f}  ensemble MSE {mse:.4f} MAE {mae:.4f}  "
              f"feat {tf:.0f}s tabpfn {tp:.0f}s", flush=True)
    info.update(feature_time=tf, tabpfn_time=tp, n_features=Xc.shape[1] if tf else "",
                notes=f"anchor={args.anchor_frac} target_frac={args.target_frac if args.mode == 'MS' else 1} "
                      f"ctx_end={args.ctx_end}")
    return np.mean(preds, 0), y


# ----------------------------------------------------------------------------- TabPFN-TS
def find_periods(v, max_top_k=12):
    """tabpfn_time_series AutoSeasonalFeature.find_seasonal_periods with the package's
    AutoSeasonalFeature.Config (linear detrend, Hann, x2 zero padding, peaks >= 5% of max,
    rounded, non-zero, unique), sorted by magnitude."""
    from scipy import fft
    from scipy.signal import find_peaks
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    N0 = len(v)
    idx = np.arange(N0)
    v = v - np.polyval(np.polyfit(idx, v, 1), idx)
    v = v * np.hanning(N0)
    N = 2 * N0
    vp = np.zeros(N)
    vp[:N0] = v
    mag = np.abs(fft.rfft(vp))
    freqs = np.fft.rfftfreq(N, d=1.0)
    mag[0] = 0.0
    pk, _ = find_peaks(mag, height=0.05 * mag.max())
    if len(pk) == 0:
        pk = np.arange(len(mag))
    top = pk[np.argsort(mag[pk])[::-1]][:max_top_k]
    per = np.zeros_like(freqs)
    per[freqs > 0] = 1.0 / freqs[freqs > 0]
    tp = np.round(per[top])
    keep = tp != 0
    tp, top = tp[keep], top[keep]
    if len(tp):
        u = np.unique(tp, return_index=True)[1]
        tp, top = tp[u], top[u]
    res = sorted(zip(tp, mag[top]), key=lambda x: x[1], reverse=True)
    return [p for p, _ in res][:max_top_k]


def ts_features(times, pos, periods, max_top_k=12):
    """Running index + CalendarFeature (year; sin/cos of gluonts indices, period - 1) +
    AutoSeasonalFeature sin/cos (0 for unfilled slots)."""
    import pandas as pd
    t = pd.DatetimeIndex(times)
    cols = [pos.astype(np.float64), t.year.to_numpy(np.float64)]
    cal = {"second_of_minute": (t.second, 60), "minute_of_hour": (t.minute, 60),
           "hour_of_day": (t.hour, 24), "day_of_week": (t.dayofweek, 7),
           "day_of_month": (t.day - 1, 30.5), "day_of_year": (t.dayofyear - 1, 365),
           "week_of_year": (t.isocalendar().week.to_numpy() - 1, 52), "month_of_year": (t.month - 1, 12)}
    for f, period in cal.values():
        f = np.asarray(f, np.int32)
        cols += [np.sin(2 * np.pi * f / (period - 1)), np.cos(2 * np.pi * f / (period - 1))]
    for i in range(max_top_k):
        if i < len(periods):
            a = 2 * np.pi * pos / periods[i]
            cols += [np.sin(a), np.cos(a)]
        else:
            cols += [np.zeros(len(pos)), np.zeros(len(pos))]
    return np.column_stack(cols).astype(np.float32)


def run_tabpfn_ts(Z, times, te_o, args, info):
    from tabpfn import TabPFNRegressor
    model_path = TS_CKPT if Path(TS_CKPT).exists() else "auto"
    reg = TabPFNRegressor(device="cuda", random_state=args.seed, ignore_pretraining_limits=True,
                          model_path=model_path)
    ot = Z[:, -1]
    pm, pmed = [], []
    t0 = time.perf_counter()
    for k, o in enumerate(te_o):
        s = max(0, o + 1 - args.ts_max_ctx)
        hist = ot[s:o + 1]
        periods = find_periods(hist)
        pos_c = np.arange(o + 1 - s)
        pos_f = np.arange(o + 1 - s, o + 1 - s + PRED)
        Xc = ts_features(times[s:o + 1], pos_c, periods)
        Xf = ts_features(times[o + 1:o + 1 + PRED], pos_f, periods)
        reg.fit(Xc, hist)
        out = reg.predict(Xf, output_type="main")
        pm.append(out["mean"])
        pmed.append(out["median"])
        if k % 50 == 0:
            print(f"  origin {k}/{len(te_o)}  ctx {len(hist)}  periods {periods[:4]}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    info["tabpfn_time"] = time.perf_counter() - t0
    y = Z[np.repeat(te_o, PRED) + np.tile(np.arange(1, PRED + 1), len(te_o)), -1]
    pm, pmed = np.concatenate(pm), np.concatenate(pmed)
    mse_m, mae_m = score(y, pm)
    info["notes"] = f"ckpt={Path(model_path).name} output=median; mean-output MSE {mse_m:.4f} MAE {mae_m:.4f}"
    np.savez(OUT / "preds" / f"ett_tabpfn_ts{'_' + args.tag if args.tag else ''}.npz",
             origins=te_o, mean=pm, median=pmed)
    return pmed, y


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["last", "snaive", "mean", "interval", "tabpfn_ts"], required=True)
    ap.add_argument("--mode", choices=["S", "MS"], default="S")
    ap.add_argument("--stride", type=int, default=4, help="every k-th standard test window")
    ap.add_argument("--max-origins", type=int, default=0, help="smoke: first n of the subset")
    ap.add_argument("--iv-k", type=int, default=512)
    ap.add_argument("--anchor-frac", type=float, default=0.5)
    ap.add_argument("--target-frac", type=float, default=0.5, help="MS: share of questions on OT")
    ap.add_argument("--n-ctx", type=int, default=10000)
    ap.add_argument("--ctx-end", choices=["val", "train"], default="val")
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--test-chunk", type=int, default=5000)
    ap.add_argument("--ts-max-ctx", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t_all = time.perf_counter()
    Z, times = load()
    te_o = test_origins(args.stride)
    if args.max_origins:
        te_o = te_o[:args.max_origins]
    OUT.joinpath("preds").mkdir(parents=True, exist_ok=True)
    info = {"dataset": "ETTh1", "method": args.method, "tag": args.tag, "n_origins": len(te_o),
            "n_rows": len(te_o) * PRED, "host": socket.gethostname(),
            "mode": args.mode if args.method == "interval" else "S"}
    if args.method == "interval":
        info.update(n_ctx=args.n_ctx, members=args.members, iv_k=args.iv_k)
    print(f"[data] {Z.shape} test origins {len(te_o)} (stride {args.stride})", flush=True)
    try:
        if args.method in ("last", "snaive", "mean"):
            ro, rh = np.repeat(te_o, PRED), np.tile(np.arange(1, PRED + 1), len(te_o))
            ot = Z[:, -1]
            y = ot[ro + rh]
            if args.method == "last":
                pred = ot[ro]
            elif args.method == "snaive":
                pred = ot[ro + rh - 24 * np.ceil(rh / 24).astype(int)]
            else:
                pred = np.repeat(lookback(Z, te_o, [6])[:, 0].mean(1), PRED)
        else:
            import torch
            info["gpu_name"] = torch.cuda.get_device_name(0)
            pred, y = (run_interval if args.method == "interval" else run_tabpfn_ts)(Z, times, te_o, args, info)
        assert np.isfinite(pred).all(), "non-finite predictions"
        info["mse"], info["mae"] = score(y, pred)
        info["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        info["status"], info["notes"] = "error", f"{type(e).__name__}: {e}"[:300]
    info["total_time"] = time.perf_counter() - t_all
    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = OUT / "ett.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: info.get(k, "") for k in FIELDS})
    print({k: info.get(k) for k in ["method", "mode", "status", "mse", "mae", "n_origins", "total_time"]}, flush=True)
    return 0 if info["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
