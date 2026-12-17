"""GPU (torch) version of intervals.interval_features: same questions, same answers.

The series are uploaded once; each call answers one member's questions in row chunks.
For every statistic, only the questions asking for it are computed: their windows are
gathered as a dense (rows, q, L) block masked to [start, end) & observed, then reduced.
float64 by default so the answers match the CPU float64 path up to rounding.

Extra random choices per question (features(..., unit=, anchor=), both optional):
  unit   0 = slots (window [start, end) in slot index, as before)
         1 = hours (the same window as a fraction of the axis, start * H / L .. end * H / L, on the
             patient's own clock `times`; slope is then per hour)
  anchor 0 = from the record start (as before)
         1 = back from the patient's last observation e (any sensor): (e - end, e - start],
             in the question's unit (slot index or hours)
With unit and anchor all 0 the answers equal the plain call.
"""
from __future__ import annotations

import numpy as np
import torch

from .intervals import POOL, SHAPE, STATS_ALL as STATS_EXT


def sensor_ref(Xtr: np.ndarray) -> dict:
    """Per-sensor reference from the TRAIN series (real readings only): mean, std, 0..100% quantiles."""
    C = Xtr.shape[1]
    mu, sd, qg = np.zeros(C), np.ones(C), np.zeros((C, 101))
    for c in range(C):
        v = Xtr[:, c][np.isfinite(Xtr[:, c])].astype(np.float64)
        if len(v):
            mu[c], qg[c] = v.mean(), np.quantile(v, np.linspace(0, 1, 101))
            sd[c] = v.std() if v.std() > 0 else 1.0
    return dict(mu=mu, sd=sd, qgrid=qg)


class IntervalGPU:
    def __init__(self, X: np.ndarray, device: str = "cuda", dtype=torch.float64,
                 chunk_bytes: float = 1e9, max_upload_bytes: float = 8e9, times=None, horizon=None):
        """times: optional (n, L) clock of every slot (hours; NaN = no slot). None = slot index.
        horizon: H of the hour axis (default: L, i.e. hours = slots when there is no clock)."""
        self.n, self.C, self.L = X.shape
        self.device, self.dtype, self.chunk_bytes = torch.device(device), dtype, chunk_bytes
        Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32))
        # whole data on the GPU if it fits the budget, else stream row chunks from pinned memory
        if Xt.numel() * 4 <= max_upload_bytes:
            self.X = Xt.to(self.device)
        else:
            self.X = Xt.pin_memory() if self.device.type == "cuda" else Xt
        self.t = torch.arange(self.L, device=self.device, dtype=dtype)
        # per-row clock + last observation (slot index and hours), for the extra choices
        obs = np.isfinite(X).any(1)                                          # (n, L) any sensor
        T = np.arange(self.L, dtype=np.float64)[None].repeat(self.n, 0) if times is None \
            else np.asarray(times, np.float64)
        T = np.where(np.isfinite(T), T, np.inf)                              # no slot: never in a window
        last = np.where(obs.any(1), self.L - 1 - obs[:, ::-1].argmax(1), -1)
        self.H = float(self.L if horizon is None else horizon)
        self.T = torch.as_tensor(T, device=self.device, dtype=dtype)
        self.e_slot = torch.as_tensor(last, device=self.device, dtype=dtype)
        self.e_hour = torch.as_tensor(np.where(last >= 0, T[np.arange(self.n), last.clip(0)], -np.inf),
                                      device=self.device, dtype=dtype)

    def features(self, q, unit=None, anchor=None, tau=None, lag=None) -> np.ndarray:
        """tau: (K,) threshold per question, used by the pool stats (ppv, mpv, mipv, lspv) only.
        lag: (K,) lag in slots per question, used by the shape stat acf only."""
        chan, start, end, stat = (np.asarray(a) for a in q)
        K = len(chan)
        tau = np.zeros(K) if tau is None else np.asarray(tau, np.float64)
        lag = np.ones(K, int) if lag is None else np.asarray(lag, int)
        extra = unit is not None or anchor is not None
        unit = np.zeros(K, bool) if unit is None else np.asarray(unit, bool)
        anchor = np.zeros(K, bool) if anchor is None else np.asarray(anchor, bool)
        out = torch.empty(self.n, K, dtype=torch.float32, device=self.device)
        tt = lambda a: torch.as_tensor(a, device=self.device)  # noqa: E731
        groups = []
        for s in np.unique(stat):
            j = np.flatnonzero(stat == s)
            g = dict(name=STATS_EXT[s], j=tt(j), c=tt(chan[j]), tau=tt(tau[j]).to(self.dtype),
                     a0=tt(start[j]).to(self.dtype), b0=tt(end[j]).to(self.dtype), lag=tt(lag[j]).long())
            if extra:
                sc = np.where(unit[j], self.H / self.L, 1.0)                 # slots -> hours
                g.update(a=tt(start[j] * sc).to(self.dtype), b=tt(end[j] * sc).to(self.dtype),
                         u=tt(unit[j]), e=tt(anchor[j]))
            else:
                g["W"] = self._window(start[j], end[j])
            groups.append(g)
        # rows per chunk from the biggest group: ~6 (plain) / ~9 (extra) live (rows, q, L) tensors
        big = max(len(g["j"]) for g in groups)
        per_row = big * self.L * torch.finfo(self.dtype).bits // 8 * (9 if extra else 6)
        step = max(1, int(self.chunk_bytes // max(per_row, 1)))
        for r0 in range(0, self.n, step):
            xr = self.X[r0:r0 + step].to(self.device, non_blocking=True)
            for g in groups:
                v = xr[:, g["c"], :].to(self.dtype)                          # (r, q, L)
                if not extra:
                    m = torch.isfinite(v) & g["W"]                           # observed & in window
                    if g["name"] in POOL:
                        out[r0:r0 + step, g["j"]] = self._pool(g["name"], v, m, g["tau"], g["a0"], g["b0"]).float()
                    elif g["name"] in SHAPE:
                        out[r0:r0 + step, g["j"]] = self._shape(g["name"], v, m, g["a0"], g["b0"], g["lag"],
                                                                g["W"]).float()
                    else:
                        out[r0:r0 + step, g["j"]] = self._stat(g["name"], v, m).float()
                    continue
                sl = slice(r0, r0 + step)
                u = g["u"][None, :, None]
                pos = torch.where(u, self.T[sl][:, None, :], self.t)          # (r, q, L) slot or hour
                e = torch.where(g["u"][None], self.e_hour[sl][:, None], self.e_slot[sl][:, None])  # (r, q)
                a, b = g["a"][None], g["b"][None]
                W_start = (pos >= a[..., None]) & (pos < b[..., None])
                W_end = (pos > (e - b)[..., None]) & (pos <= (e - a)[..., None])
                W = torch.where(g["e"][None, :, None], W_end, W_start)
                m = torch.isfinite(v) & W
                out[r0:r0 + step, g["j"]] = self._stat(g["name"], v, m, t=torch.where(m, pos, 0)).float()
        return out.cpu().numpy()

    # ---------------------------------------------------------------- 3 extra question parts
    def _series(self):
        """(n, 3C, L) float32, same placement as self.X: raw | change since the previous reading of that
        sensor | gap (slots) since the previous reading. First reading of a sensor: NaN in change / gap."""
        if getattr(self, "_S", None) is not None:
            return self._S
        out = []
        t = torch.arange(self.L, device=self.device)
        for r0 in range(0, self.n, 4096):
            x = self.X[r0:r0 + 4096].to(self.device)
            obs = torch.isfinite(x)
            idx = torch.where(obs, t, -1)
            prev = torch.cummax(idx, -1).values
            prev = torch.cat([torch.full_like(prev[..., :1], -1), prev[..., :-1]], -1)
            ok = obs & (prev >= 0)
            nan = torch.tensor(float("nan"), device=self.device)
            d = torch.where(ok, x - x.gather(-1, prev.clamp(min=0)), nan)
            g = torch.where(ok, (t - prev).float(), nan)
            out.append(torch.cat([x, d, g], 1).to(self.X.device))
        self._S = torch.cat(out, 0)
        return self._S

    def features_x(self, q, parts, ref) -> np.ndarray:
        """Questions with 3 extra parts (each 0 = plain, then the answer equals features(q)):
          tr   transform  0 raw | 1 change between consecutive readings | 2 time gap between readings
          fk   filter     0 all readings | 1 only readings with raw value > tau | 2 only < tau,
                          tau = TRAIN quantile fq of that sensor (ref["qgrid"])
          cmp  compare    0 none | 1 minus the same question on the previous window of the same length
                          | 2 minus the same question on sensor chan2, both on z-scored values (ref mu / sd)
        ref: dict(mu (C,), sd (C,), qgrid (C, 101)) from the train series only (sensor_ref)."""
        chan, start, end, stat = (np.asarray(a) for a in q)
        K = len(chan)
        tr, fk, fq, cmp, c2 = (np.asarray(parts[k]) for k in ("tr", "fk", "fq", "cmp", "chan2"))
        j1, j2 = np.flatnonzero(cmp == 1), np.flatnonzero(cmp == 2)
        z = cmp == 2
        ln = end - start
        cat = lambda *a: np.concatenate(a)  # noqa: E731
        # atoms: the main answer of every question, then the reference answers (previous window, other sensor)
        A = dict(c=cat(chan, chan[j1], c2[j2]), a=cat(start, np.maximum(0, start[j1] - ln[j1]), start[j2]),
                 b=cat(end, start[j1], end[j2]), s=cat(stat, stat[j1], stat[j2]), tr=cat(tr, tr[j1], tr[j2]),
                 fk=cat(fk, fk[j1], fk[j2]), fq=cat(fq, fq[j1], fq[j2]), z=cat(z, z[j1], z[j2]))
        v = self._atoms(A, ref)
        out = v[:, :K].copy()
        out[:, j1] -= v[:, K:K + len(j1)]
        out[:, j2] -= v[:, K + len(j1):]
        return out

    def _atoms(self, A, ref) -> np.ndarray:
        S = self._series()
        C, n_at = self.C, len(A["c"])
        tau = ref["qgrid"][A["c"], np.rint(A["fq"] * 100).astype(int)]
        lo = np.where(A["fk"] == 1, tau, -np.inf)                      # keep raw > lo and raw < hi
        hi = np.where(A["fk"] == 2, tau, np.inf)
        shift = np.where(A["z"] & (A["tr"] == 0), ref["mu"][A["c"]], 0.0)
        scale = np.where(A["z"] & (A["tr"] < 2), ref["sd"][A["c"]], 1.0)
        tt = lambda a, dt=None: torch.as_tensor(a, device=self.device, dtype=dt)  # noqa: E731
        groups = []
        for s in np.unique(A["s"]):
            j = np.flatnonzero(A["s"] == s)
            groups.append(dict(name=STATS_EXT[s], j=tt(j), si=tt(A["tr"][j] * C + A["c"][j]), c=tt(A["c"][j]),
                               W=self._window(A["a"][j], A["b"][j]),
                               lo=tt(lo[j], self.dtype)[None, :, None], hi=tt(hi[j], self.dtype)[None, :, None],
                               sh=tt(shift[j], self.dtype)[None, :, None],
                               sc=tt(scale[j], self.dtype)[None, :, None]))
        out = torch.empty(self.n, n_at, dtype=torch.float32, device=self.device)
        big = max(len(g["j"]) for g in groups)
        per_row = big * self.L * torch.finfo(self.dtype).bits // 8 * 9
        step = max(1, int(self.chunk_bytes // max(per_row, 1)))
        for r0 in range(0, self.n, step):
            sr = S[r0:r0 + step].to(self.device, non_blocking=True)
            for g in groups:
                v = sr[:, g["si"], :].to(self.dtype)                         # transformed series
                raw = sr[:, g["c"], :].to(self.dtype)                        # filter is on the raw reading
                m = torch.isfinite(v) & g["W"] & (raw > g["lo"]) & (raw < g["hi"])
                out[r0:r0 + step, g["j"]] = self._stat(g["name"], (v - g["sh"]) / g["sc"], m).float()
        return out.cpu().numpy()

    def _pool(self, s: str, v, m, tau, a, b) -> torch.Tensor:
        """MultiRocket pooling of "value > tau" over the observed points of the window [a, b) (slot index).
        Empty window: NaN. Window with readings but none above tau: ppv 0, mpv 0, mipv -1, lspv 0."""
        nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
        cnt = m.sum(-1)
        p = m & (v > tau[None, :, None])
        npos = p.sum(-1)
        if s == "ppv":
            r = npos.to(self.dtype) / cnt.clamp(min=1)
        elif s == "mpv":
            r = torch.where(p, v - tau[None, :, None], 0).sum(-1) / npos.clamp(min=1)
        elif s == "mipv":
            rel = (self.t - a[:, None]) / (b - a - 1).clamp(min=1)[:, None]      # (q, L) 0..1 in window
            r = (rel[None] * p).sum(-1) / npos.clamp(min=1)
            r = torch.where(npos > 0, r, -1.0)
        else:  # lspv: runs over consecutive READINGS (missing slots are skipped, not breaks)
            c = torch.cumsum(p.to(torch.int32), -1)
            reset = torch.cummax(torch.where(m & ~p, self.t.long(), -1), -1).values
            base = torch.where(reset >= 0, c.gather(-1, reset.clamp(min=0)), 0)
            r = (c - base).amax(-1).to(self.dtype) / cnt.clamp(min=1)
        return torch.where(cnt > 0, r.to(self.dtype), nan)

    def _shape(self, s: str, v, m, a, b, lag, W) -> torch.Tensor:
        """Rhythm / shape stats on the observed points of the window [a, b) (slot index), no filling.
        NaN when undefined: xrate / rchg need >= 2 readings, skew >= 3, ppos >= 1, acf >= 3 observed pairs.
        Constant window (std 0): rchg 0, skew 0, acf NaN."""
        nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
        cnt = m.sum(-1)
        n = cnt.clamp(min=1)
        v0 = torch.where(m, v, 0)
        mean = v0.sum(-1) / n
        if s == "ppos":
            idx = torch.where(m, v, -float("inf")).argmax(-1).to(self.dtype)   # first max
            r = (idx - a[None]) / (b - a - 1).clamp(min=1)[None]
            return torch.where(cnt > 0, r, nan)
        dev = torch.where(m, v - mean[..., None], 0)
        sd = ((dev ** 2).sum(-1) / n).sqrt()
        if s == "skew":
            r = (dev ** 3).sum(-1) / n / torch.where(sd > 0, sd, 1) ** 3
            return torch.where(cnt >= 3, torch.where(sd > 0, r, 0), nan)
        if s == "acf":  # pairs (t, t + k), both observed and inside the window; Pearson over the pairs
            L = v.shape[-1]
            j = (self.t.long()[None, :] + lag[:, None]).clamp(max=L - 1)          # (q, L)
            jj = j[None].expand(v.shape[0], -1, -1)
            ok = m & m.gather(-1, jj) & ((self.t.long()[None, :] + lag[:, None]) < L)[None]
            x = torch.where(ok, v, 0)
            y = torch.where(ok, v.gather(-1, jj), 0)
            np_ = ok.sum(-1)
            k = np_.clamp(min=1)
            mx, my = x.sum(-1) / k, y.sum(-1) / k
            dx = torch.where(ok, x - mx[..., None], 0)
            dy = torch.where(ok, y - my[..., None], 0)
            vx, vy = (dx ** 2).sum(-1), (dy ** 2).sum(-1)
            ok2 = (np_ >= 3) & (vx > 0) & (vy > 0)
            r = (dx * dy).sum(-1) / torch.where(ok2, (vx * vy).sqrt(), 1)
            return torch.where(ok2, r, nan)
        # consecutive readings inside the window
        idx = torch.where(m, self.t.long(), -1)
        prev = torch.cummax(idx, -1).values
        prev = torch.cat([torch.full_like(prev[..., :1], -1), prev[..., :-1]], -1)
        ok = m & (prev >= 0)
        pv = v.gather(-1, prev.clamp(min=0))
        if s == "xrate":
            pos = v >= mean[..., None]
            ppos = pv >= mean[..., None]
            r = (ok & (pos != ppos)).sum(-1).to(self.dtype) / (cnt - 1).clamp(min=1)
            return torch.where(cnt >= 2, r, nan)
        # rchg
        r = torch.where(ok, (v - pv).abs(), 0).sum(-1) / (cnt - 1).clamp(min=1) / torch.where(sd > 0, sd, 1)
        return torch.where(cnt >= 2, torch.where(sd > 0, r, 0), nan)

    def _window(self, a, b):
        t = torch.arange(self.L, device=self.device)
        a = torch.as_tensor(a, device=self.device)[:, None]
        b = torch.as_tensor(b, device=self.device)[:, None]
        return (t >= a) & (t < b)                                    # (q, L)

    def _stat(self, s: str, v: torch.Tensor, m: torch.Tensor, t=None) -> torch.Tensor:
        """t: time axis for slope (default slot index; (r, q, L) with 0 off the mask for hours)."""
        nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
        cnt = m.sum(-1)
        if s == "count":
            return cnt.to(self.dtype)
        v0 = torch.where(m, v, 0)
        n = cnt.clamp(min=1)
        mean = v0.sum(-1) / n
        if s == "mean":
            return torch.where(cnt > 0, mean, nan)
        if s == "std":
            var = (torch.where(m, v - mean[..., None], 0) ** 2).sum(-1) / n
            return torch.where(cnt >= 2, var.sqrt(), nan)
        if s == "range":  # (max - min) / count
            hi = torch.where(m, v, -float("inf")).amax(-1)
            lo = torch.where(m, v, float("inf")).amin(-1)
            return torch.where(cnt > 0, (hi - lo) / n, nan)
        if s in ("min", "max"):
            inf = float("inf") if s == "min" else -float("inf")
            r = torch.where(m, v, inf)
            r = r.amin(-1) if s == "min" else r.amax(-1)
            return torch.where(cnt > 0, r, nan)
        if s == "last":
            idx = torch.where(m, self.t.long(), -1).amax(-1)
            val = v.gather(-1, idx.clamp(min=0)[..., None])[..., 0]
            return torch.where(cnt > 0, val, nan)
        if s == "slope":
            t = self.t if t is None else t
            tm = (t * m).sum(-1) / n
            dt = (t - tm[..., None]) * m
            var = (dt ** 2).sum(-1)
            cov = (dt * (v0 - mean[..., None])).sum(-1)
            ok = (cnt >= 2) & (var > 0)
            return torch.where(ok, cov / torch.where(var > 0, var, 1), nan)
        if s in ("q10", "median", "q90"):
            qv = {"q10": 0.1, "median": 0.5, "q90": 0.9}[s]
            srt = torch.where(m, v, float("inf")).sort(-1).values
            pos = (cnt - 1).clamp(min=0).to(self.dtype) * qv
            lo = pos.floor().long()
            hi = torch.minimum(lo + 1, (cnt - 1).clamp(min=0))
            a = srt.gather(-1, lo[..., None])[..., 0]
            b = srt.gather(-1, hi[..., None])[..., 0]
            return torch.where(cnt > 0, a + (b - a) * (pos - lo), nan)
        # change since the previous observed point inside the window
        idx = torch.where(m, self.t.long(), -1)
        prev = torch.cummax(idx, -1).values
        prev = torch.cat([torch.full_like(prev[..., :1], -1), prev[..., :-1]], -1)
        ok = m & (prev >= 0)
        d0 = torch.where(ok, v - v.gather(-1, prev.clamp(min=0)), 0)
        nd = ok.sum(-1)
        dmean = d0.sum(-1) / nd.clamp(min=1)
        if s == "dmean":
            return torch.where(nd > 0, dmean, nan)
        if s == "dmaxabs":
            return torch.where(nd > 0, torch.where(ok, d0.abs(), -1).amax(-1), nan)
        dvar = (torch.where(ok, d0 - dmean[..., None], 0) ** 2).sum(-1) / nd.clamp(min=1)
        return torch.where(nd >= 2, dvar.sqrt(), nan)
