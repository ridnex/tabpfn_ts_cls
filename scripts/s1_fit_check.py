"""Fit check for the attention-free Stage 1 (src/tsfm/model/hybrid.py, kind "mlp"): before any
distillation, can MLPStage1 copy the teacher's Stage 1 output? Synthetic data only for fitting.

    python scripts/s1_fit_check.py --out runs/s1_fit

1. Cache (teacher, frozen). Synthetic tasks (TableSampler, v2 sizes) go through the official
   classifier (teacher_pass -> model input). Per task, `n_cols` random column tokens: column
   summaries A/B/C over ALL train rows, and for `n_rows` train + `n_rows` test rows the Stage 1
   input (cell embedding + label embedding on train rows) and the teacher's Stage 1 output
   (row-chunked inference path: inducing hidden states from all train rows, then per row).
   Pools: train ts / table, held-out val ts / table, and P19 split 1 (members 0-3, real data,
   never fitted).
2. Fit MLPStage1 for depth x summary (none = no column context, A, AB, ABC) x data (mix = 50/50
   ts / table, ts = ts only; same number of tasks), loss MSE / var(target). Baseline: identity
   (Stage 1 skipped). R^2 = 1 - SSE / SST (SST around the per-task, per-dim mean), all rows
   and test rows only, per held-out pool -> <out>/results.csv.
3. Best by val-ts R^2 -> <out>/best.ckpt (student checkpoint: teacher + fitted Stage 1) for the
   P19 plug-in test (scripts/eval_raindrop.py --student); all fitted Stage 1s -> <out>/mlps.pt.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import yaml
from tabpfn.model_loading import load_model

from tsfm.data.tables import Captured, Table, TableConfig, teacher_pass
from tsfm.distill import Prefetch
from tsfm.model.hybrid import DEFAULT_BASE_CKPT, MLPStage1, _col_summary, save_student, set_hybrid
from tsfm.model.intervals import STATS, interval_features, sample_questions

ROOT = Path(__file__).resolve().parents[1]
P19 = ROOT / "data/raindrop_p19/p19_raindrop.npz"


@torch.no_grad()
def extract(model, c: Captured, rng: np.random.Generator, n_rows: int, n_cols: int,
            n_ctx: int = 2048) -> dict | None:
    """Stage 1 input / teacher output on sampled cells + column summaries (see module doc)."""
    x, y = c.x.cuda(), c.y.cuda()
    if y.dim() == 3:
        y = y.squeeze(-1)
    N = y.shape[0]
    with torch.autocast("cuda", dtype=torch.float16):  # as the classifier runs on V100
        xg, ycol, _ = model._preprocess_and_group(x, y, N, None)
        R, C = xg.shape[1], xg.shape[2]
        cols = torch.from_numpy(np.sort(rng.choice(C, min(n_cols, C), replace=False))).cuda()
        xg = xg[:, :, cols]
        hidden = model._compute_all_inducing_hidden(model.feature_distribution_embedder.layers, xg, N,
                                                    ycol, 4, enable_torch_compile=False)
        tr = rng.choice(N, min(n_rows, N), replace=False)
        te = N + rng.choice(R - N, min(n_rows, R - N), replace=False)
        rows = torch.from_numpy(np.concatenate([tr, te])).cuda()
        e = model.x_embed(xg[:, rows])
        e[:, :len(tr)] = e[:, :len(tr)] + ycol[:, torch.from_numpy(tr).cuda()].unsqueeze(2)
        target, _ = model.feature_distribution_embedder(e, num_train_rows=0, cached_hidden=hidden)
        st = _col_summary(model, xg, N, ycol, model._prepare_y(y, N, 1), "ABC")
        # context train rows for the attention variants (pooled over a sample of the train rows)
        ctx = torch.from_numpy(np.sort(rng.choice(N, min(n_ctx, N), replace=False))).cuda()
        xc, yc = xg[0, ctx], ycol[0, ctx]
    if not (torch.isfinite(target).all() and torch.isfinite(e).all()
            and all(torch.isfinite(v).all() for v in st.values())):
        return None
    return {"e": e[0].half().cpu(), "t": target[0].half().cpu(), "n_tr": len(tr), "kind": c.kind,
            "xc": xc.half().cpu(), "yc": yc.half().cpu(),
            **{k: v[0].float().cpu() for k, v in st.items()}}


def p19_tasks(n: int, max_test: int) -> list[Captured]:
    """P19 split 1 as in eval_raindrop.py (interval K=512, static appended), members 0..n-1."""
    d = np.load(P19)
    tr, te = d["s1_train"], d["s1_test"][:max_test]
    X, y, S = d["X"], d["y"], d["static"]
    C, L = X.shape[1:]
    out = []
    for i in range(n):
        q = sample_questions(C, L, 512, np.random.default_rng(i), len(STATS))
        Ftr = np.hstack([interval_features(X[tr], q), S[tr]]).astype(np.float32)
        Fte = np.hstack([interval_features(X[te], q), S[te]]).astype(np.float32)
        out.append(teacher_pass(Table(Ftr, y[tr], Fte, y[te], "p19"), seed=i))
    return out


def build_cache(model, args, rng) -> dict[str, list[dict]]:
    dc = yaml.safe_load(open(ROOT / "configs/distill_v2.yaml"))["data"]
    quota = {"val_ts": args.n_val_ts, "val_table": args.n_val_table,
             "train_ts": args.n_ts, "train_table": args.n_table}
    pools: dict[str, list[dict]] = {k: [] for k in quota}
    want_ts = args.n_val_ts + args.n_ts
    tc = TableConfig(**{**dc, "ts_frac": want_ts / (want_ts + args.n_val_table + args.n_table)})
    pre = Prefetch(tc, args.seed, args.workers, 2 * args.workers)
    t0 = time.time()
    try:
        while any(len(pools[k]) < q for k, q in quota.items()):
            c = pre.get()
            kind = "ts" if c.kind.startswith("ts") else "table"
            dest = next((k for k in (f"val_{kind}", f"train_{kind}") if len(pools[k]) < quota[k]), None)
            if dest is None:
                continue
            item = extract(model, c, rng, args.n_rows, args.n_cols, args.n_ctx)
            if item is not None:
                pools[dest].append(item)
            n = sum(map(len, pools.values()))
            if n % 25 == 0:
                print(f"[cache] {n}/{sum(quota.values())} tasks "
                      f"{ {k: len(v) for k, v in pools.items()} } {time.time() - t0:.0f}s", flush=True)
    finally:
        pre.close()
    pools["p19"] = [it for c in p19_tasks(args.n_p19, 4000)
                    if (it := extract(model, c, rng, args.n_rows, args.n_cols, args.n_ctx)) is not None]
    print(f"[cache] done in {time.time() - t0:.0f}s, p19 tasks {len(pools['p19'])}", flush=True)
    # data workers are gone now: the whole cache (~9 GB) fits on the GPU for the fits
    return {k: [{n: (v.cuda() if torch.is_tensor(v) else v) for n, v in it.items()} for it in pool]
            for k, pool in pools.items()}


def stats_of(it: dict, summary: str) -> dict:
    st = {"A": it["A"][None] * (summary != "none")}  # "none": no column information
    for k in ("B", "m", "p", "yk"):
        st[k] = it[k][None]
    return st


X_EMBED = None  # teacher x_embed (frozen), for the attention context cells


def predict(mlp: MLPStage1, it: dict, summary: str) -> torch.Tensor:
    st = stats_of(it, summary)
    if hasattr(mlp, "attn"):
        ec = X_EMBED(it["xc"].float()) + it["yc"].float()[:, None]  # (n_ctx, C, E)
        st["H"] = mlp.attn.pool(ec[None])
    return mlp(it["e"].float()[None], st)[0]


def fit(it_pool: list[dict], depth: int, summary: str, args, E: int, G: int, attn: int = 0) -> MLPStage1:
    torch.manual_seed(args.seed)
    mlp = MLPStage1(E, depth, args.hidden, "A" if summary == "none" else summary, G, attn).cuda()
    opt = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    g = np.random.default_rng(args.seed)
    for _ in range(args.steps):
        loss = 0.0
        for j in g.integers(0, len(it_pool), args.batch):
            it = it_pool[j]
            t = it["t"].float()
            loss = loss + ((predict(mlp, it, summary) - t) ** 2).mean() / t.var().clamp_min(1e-6)
        opt.zero_grad(set_to_none=True)
        (loss / args.batch).backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
        opt.step()
        sched.step()
    return mlp.eval()


@torch.no_grad()
def r2(pool: list[dict], pred_fn) -> tuple[float, float]:
    """Pooled R^2 over tasks (all rows, test rows only); SST around the per-task, per-dim mean."""
    sse = sst = sse_te = sst_te = 0.0
    for it in pool:
        t, p = it["t"].float(), pred_fn(it).float()
        d2 = ((p - t) ** 2).sum(-1)  # (rows, cols)
        v2 = ((t - t.mean((0, 1))) ** 2).sum(-1)
        n = it["n_tr"]
        sse, sst = sse + d2.sum().item(), sst + v2.sum().item()
        sse_te, sst_te = sse_te + d2[n:].sum().item(), sst_te + v2[n:].sum().item()
    return 1 - sse / sst, 1 - sse_te / max(sst_te, 1e-12)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "runs/s1_fit"))
    p.add_argument("--n-ts", type=int, default=300)  # train ts tasks (mix uses half)
    p.add_argument("--n-table", type=int, default=150)
    p.add_argument("--n-val-ts", type=int, default=48)
    p.add_argument("--n-val-table", type=int, default=24)
    p.add_argument("--n-p19", type=int, default=4)
    p.add_argument("--n-rows", type=int, default=128)  # train rows and test rows per task
    p.add_argument("--n-cols", type=int, default=128)
    p.add_argument("--depths", default="1,3")
    p.add_argument("--summaries", default="none,A,AB,ABC")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--attn", default="0")  # inducing points of the v5 attention (0 = v4 MLP)
    p.add_argument("--data", default="mix,ts")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
    model.cuda().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    E, G = model.x_embed.out_features, model.x_embed.in_features
    global X_EMBED
    X_EMBED = model.x_embed
    pools = build_cache(model, args, np.random.default_rng(args.seed))
    held = {k: pools[k] for k in ("val_ts", "val_table", "p19")}
    data = {"mix": pools["train_ts"][:args.n_ts // 2] + pools["train_table"][:args.n_ts // 2],
            "ts": pools["train_ts"]}

    rows, mlps = [], {}

    def record(name: str, cfg: dict, fn, fit_s: float) -> None:
        row = {"name": name, **cfg, "fit_s": round(fit_s, 1)}
        for k, pool in held.items():
            row[f"r2_{k}"], row[f"r2_test_{k}"] = (round(v, 4) for v in r2(pool, fn))
        rows.append(row)
        print("[fit] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    record("identity", {"depth": 0, "summary": "-", "data": "-", "attn": 0}, lambda it: it["e"], 0.0)
    for data_name, depth, summary, attn in itertools.product(
            args.data.split(","), map(int, args.depths.split(",")), args.summaries.split(","),
            map(int, args.attn.split(","))):
        t0 = time.time()
        mlp = fit(data[data_name], depth, summary, args, E, G, attn)
        name = f"d{depth}_{summary}_{data_name}" + (f"_att{attn}" if attn else "")
        mlps[name] = {k: v.cpu() for k, v in mlp.state_dict().items()}
        record(name, {"depth": depth, "summary": summary, "data": data_name, "attn": attn},
               lambda it, m=mlp, s=summary: predict(m, it, s), time.time() - t0)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    torch.save(mlps, out / "mlps.pt")

    cand = [r for r in rows if r["summary"] not in ("-", "none")]
    if any(r["attn"] for r in cand):  # plug-in test for the best attention variant
        cand = [r for r in cand if r["attn"]]
    best = max(cand, key=lambda r: r["r2_val_ts"])
    print(f"[best] {best['name']} (by val-ts R^2)", flush=True)
    student, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
    set_hybrid(student, {"s1": {"kind": "mlp", "depth": best["depth"], "hidden": args.hidden,
                                "summary": best["summary"], "attn": best["attn"]}})
    student.feature_distribution_embedder.tsfm_mlp.load_state_dict(mlps[best["name"]])
    save_student(student, out / "best.ckpt", extra={"note": f"s1 fit check {best['name']}"})
    print(f"[done] {out / 'results.csv'}  {out / 'best.ckpt'}", flush=True)


if __name__ == "__main__":
    main()
