"""KE02-01 gas well, forecasting version of the interval method: rolling weekly evaluation.

Every week of 2025 (data ends 2025-09-29 -> 38 full weeks): context = the 3 months before the
week (rows whose target is known before the week starts), test = forecast origins every hour
inside the week, horizons 1 h / 6 h / 24 h (6 / 36 / 144 ten-minute steps). Total Massrate is
the target; 7 sensors are inputs. 10-min grid, NaN where nothing was recorded (NaN kept).

Methods:
  last       persistence
  interval   ours: row per (origin, h) -> (y(o+h) - y(o)) / sd, z-units of the week's context.
             Columns: K random questions on the 24 h lookback (src/tsfm/model/intervals_fc.py:
             half the windows end at the origin, level stats relative to each channel's last
             value), weighted budget --target-frac on Massrate, rest on the 7 sensors;
             last value + age per channel; Massrate lags; value 24 h before o+h; h; hour of o+h.
             --members members (new questions + context sample), means averaged.
  tabpfn_ts  TabPFN-TS re-implementation (see scripts/forecast_ett.py) on Massrate alone,
             context = its last 3 months up to the origin (recorded points), origins every 6 h
             (per-origin fits are expensive); ours / persistence are also scored on this subset.

    python scripts/forecast_ke02_fc.py --method interval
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
from forecast_ke02 import load  # noqa: E402

OUT = PROJ / "results/forecast"
HS = (6, 36, 144)  # 1 h, 6 h, 24 h
L = 144  # lookback 24 h
WEEK, CTX = 7 * 144, 90 * 144  # steps
TGT = 7  # Massrate column
LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
FIELDS = ["timestamp", "method", "tag", "subset", "horizon_h", "r2", "mae", "rmse", "r2_last", "mae_last", "n_test", "n_weeks",
          "n_ctx", "members", "iv_k", "n_features", "tabpfn_time", "total_time", "gpu_name", "host", "notes"]


def week_bounds(times):
    i0 = int(np.searchsorted(times, np.datetime64("2025-01-01T00:00")))
    n = (len(times) - i0) // WEEK
    return [(i0 + w * WEEK, i0 + (w + 1) * WEEK) for w in range(n)]


def pairs(mr, origins, end):
    """(origin, h) with recorded y(o) and y(o+h), o+h < end."""
    o = np.repeat(origins, len(HS))
    h = np.tile(HS, len(origins))
    ok = (o + h < end) & np.isfinite(mr[np.minimum(o + h, len(mr) - 1)]) & np.isfinite(mr[o])
    return o[ok], h[ok]


def metrics(y, p):
    e = p - y
    return dict(r2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), mae=np.abs(e).mean(),
                rmse=np.sqrt((e ** 2).mean()))


# ----------------------------------------------------------------------------- ours
def build(G, times, o, h, q, mu, sd, s_only=False, orig=False):
    from tsfm.model.intervals_fc import answer, last_obs
    uo, inv = np.unique(o, return_inverse=True)
    w = uo[:, None] + np.arange(-L + 1, 1)[None, :]
    W = ((G[w] - mu) / sd).transpose(0, 2, 1).astype(np.float32)  # (n, 8, L)
    if orig:  # classification version as is: interval answers + h -> y(o+h) directly
        from tsfm.model.intervals import interval_features
        X = np.column_stack([interval_features(W, q)[inv], h]).astype(np.float32)
        return X, np.zeros(len(o), np.float32)
    lv, la = last_obs(W, 1)
    lv, la = lv[..., 0], la[..., 0]
    F = answer(W, q, ref=lv)
    z = (G[:, TGT] - mu[TGT]) / sd[TGT]
    zb = z[uo]
    lags = z[uo[:, None] - np.array(LAGS)[None, :]] - zb[:, None]
    if s_only:  # S mode: no other-channel columns
        lv, la = lv[:, [TGT]], la[:, [TGT]]
    Fo = np.hstack([F, lv, la, lags])[inv]
    zb = zb[inv]
    seas = z[o + h - 144] - zb
    hour = (times[o + h].astype("datetime64[m]").astype(np.int64) // 60 % 24).astype(np.float32)
    a = 2 * np.pi * hour / 24
    X = np.hstack([Fo, np.column_stack([seas, h, hour, np.sin(a), np.cos(a)])]).astype(np.float32)
    return X, zb


def run_interval(G, times, weeks, args, info):
    from forecast_p12 import regressor
    from tsfm.model.intervals_fc import sample_questions
    mr = G[:, TGT]
    weights = [(1 - args.target_frac) / 7] * 7 + [args.target_frac]
    chans, s_only = (range(8), False) if args.mode == "MS" else ([TGT], True)
    if s_only:
        weights = None
    cache = OUT / "preds" / f"ke02fc_{args.method}{'_' + args.tag if args.tag else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    O, Hh, P = [], [], []
    tp = 0.0
    for wk, (ws, we) in enumerate(weeks):
        f = cache / f"week{wk:02d}.npz"
        if f.exists():
            d = np.load(f)
            O.append(d["o"]), Hh.append(d["h"]), P.append(d["pred"])
            continue
        to, th = pairs(mr, np.arange(ws, we, 6), len(mr))
        co_all, ch_all = pairs(mr, np.arange(max(L, ws - CTX), ws), ws)
        if len(to) == 0 or len(co_all) < 100:
            print(f"week {wk}: skipped (test {len(to)}, ctx {len(co_all)})", flush=True)
            continue
        seg = G[ws - CTX:ws]
        mu = np.nanmean(seg, 0)
        sd = np.nanstd(seg, 0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        t0 = time.perf_counter()
        pred = 0.0
        for m in range(args.members):
            rng = np.random.default_rng(args.seed * 100000 + wk * 100 + m)
            if args.method == "orig":
                from tsfm.model import intervals as cls_iv
                q = cls_iv.sample_questions(8, L, args.iv_k, rng)
            else:
                q = sample_questions(L, args.iv_k, rng, channels=chans, weights=weights,
                                     anchor_frac=args.anchor_frac)
            pick = rng.choice(len(co_all), min(args.n_ctx, len(co_all)), replace=False)
            co, ch = co_all[pick], ch_all[pick]
            Xc, zc = build(G, times, co, ch, q, mu, sd, s_only, args.method == "orig")
            yc = (mr[co + ch] - mu[TGT]) / sd[TGT] - zc
            Xt, zt = build(G, times, to, th, q, mu, sd, s_only, args.method == "orig")
            reg = regressor(args.seed * 1000 + m).fit(Xc, yc)
            pred = pred + (zt + reg.predict(Xt)) * sd[TGT] + mu[TGT]
        pred = (pred / args.members).astype(np.float32)
        tp += time.perf_counter() - t0
        np.savez(f, o=to, h=th, pred=pred)
        O.append(to), Hh.append(th), P.append(pred)
        r = {hh: metrics(mr[to[th == hh] + hh], pred[th == hh])["r2"] for hh in HS}
        rl = {hh: metrics(mr[to[th == hh] + hh], mr[to[th == hh]])["r2"] for hh in HS}
        print(f"week {wk} {str(times[ws])[:10]}: test {len(to)} ctx {len(co_all)}->{len(co)} cols {Xc.shape[1]} "
              f"R2 1h/6h/24h {r[6]:.3f}/{r[36]:.3f}/{r[144]:.3f}  (last {rl[6]:.3f}/{rl[36]:.3f}/{rl[144]:.3f})  "
              f"{tp:.0f}s", flush=True)
        info["n_features"] = Xc.shape[1]
    info.update(tabpfn_time=tp, notes=f"mode={args.mode} anchor={args.anchor_frac} target_frac={args.target_frac}")
    return np.concatenate(O), np.concatenate(Hh), np.concatenate(P)


# ----------------------------------------------------------------------------- TabPFN-TS
def run_tabpfn_ts(G, times, weeks, args, info):
    from tabpfn import TabPFNRegressor
    from forecast_ett import TS_CKPT, find_periods, ts_features
    mr = G[:, TGT]
    model_path = TS_CKPT if Path(TS_CKPT).exists() else "auto"
    reg = TabPFNRegressor(device="cuda", random_state=args.seed, ignore_pretraining_limits=True,
                          model_path=model_path)
    O, Hh, P = [], [], []
    t0 = time.perf_counter()
    for wk, (ws, we) in enumerate(weeks):
        for o in np.arange(ws, we, 36):  # every 6 h
            if not np.isfinite(mr[o]):
                continue
            hs = np.array([h for h in HS if o + h < len(mr) and np.isfinite(mr[o + h])])
            if len(hs) == 0:
                continue
            s = o + 1 - CTX
            pos = np.arange(CTX)
            ok = np.isfinite(mr[s:o + 1])
            if ok.sum() < 100:
                continue
            per = find_periods(mr[s:o + 1][ok])
            reg.fit(ts_features(times[s:o + 1][ok], pos[ok], per), mr[s:o + 1][ok])
            out = reg.predict(ts_features(times[o + hs], CTX - 1 + hs, per), output_type="main")
            O.append(np.full(len(hs), o)), Hh.append(hs), P.append(out["median"])
        print(f"week {wk}: {time.perf_counter() - t0:.0f}s", flush=True)
    info["tabpfn_time"] = time.perf_counter() - t0
    info["notes"] = f"ckpt={Path(model_path).name} output=median, origins every 6h, ctx 3 months recorded points"
    return np.concatenate(O), np.concatenate(Hh), np.concatenate(P).astype(np.float32)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["last", "interval", "orig", "tabpfn_ts"], required=True)
    ap.add_argument("--iv-k", type=int, default=512)
    ap.add_argument("--target-frac", type=float, default=0.5)
    ap.add_argument("--mode", choices=["S", "MS"], default="MS", help="S: Massrate only")
    ap.add_argument("--anchor-frac", type=float, default=0.5)
    ap.add_argument("--n-ctx", type=int, default=10000)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--max-weeks", type=int, default=0, help="smoke: first n weeks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t_all = time.perf_counter()
    G, times = load()
    mr = G[:, TGT]
    weeks = week_bounds(times)
    if args.max_weeks:
        weeks = weeks[:args.max_weeks]
    print(f"[data] grid {G.shape} weeks {len(weeks)} ({times[weeks[0][0]]} .. {times[weeks[-1][1] - 1]})", flush=True)
    info = {"method": args.method, "tag": args.tag, "host": socket.gethostname(), "n_weeks": len(weeks)}
    if args.method in ("interval", "orig"):
        info.update(n_ctx=args.n_ctx, members=args.members, iv_k=args.iv_k)
    if args.method == "last":
        o, h = pairs(mr, np.concatenate([np.arange(a, b, 6) for a, b in weeks]), len(mr))
        pred = mr[o]
    else:
        import torch
        info["gpu_name"] = torch.cuda.get_device_name(0)
        o, h, pred = (run_interval if args.method in ("interval", "orig") else run_tabpfn_ts)(G, times, weeks, args, info)
    name = f"{args.method}{'_' + args.tag if args.tag else ''}"
    OUT.joinpath("preds").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "preds" / f"ke02fc_{name}.npz", o=o, h=h, pred=pred)
    info["total_time"] = time.perf_counter() - t_all
    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sub6 = (o - np.array([a for a, _ in weeks])[np.searchsorted([a for a, _ in weeks], o, "right") - 1]) % 36 == 0
    path = OUT / "ke02_fc.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for subset, keep in (("hourly", np.ones(len(o), bool)), ("6h", sub6)):
            if args.method == "tabpfn_ts" and subset == "hourly":
                continue
            for hh in HS:
                k = keep & (h == hh)
                if not k.any():
                    continue
                mt = metrics(mr[o[k] + hh], pred[k])
                ml = metrics(mr[o[k] + hh], mr[o[k]])  # persistence on the same rows
                w.writerow({**{kk: info.get(kk, "") for kk in FIELDS}, "subset": subset, "horizon_h": hh // 6,
                            "n_test": int(k.sum()), **mt, "r2_last": ml["r2"], "mae_last": ml["mae"]})
                print(f"[{name}] {subset} {hh // 6:>2}h: R2 {mt['r2']:.4f} MAE {mt['mae']:.1f} "
                      f"RMSE {mt['rmse']:.1f} n {k.sum()}  | last R2 {ml['r2']:.4f} MAE {ml['mae']:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
