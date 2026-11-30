"""Why is our table better? Ours 256-8-1 vs RocketPFN masked g1, P12 / P19, Raindrop splits, static included.

    python scripts/table_analysis.py --dataset P12 --split 1     # one split -> results/table_analysis/
    python scripts/table_analysis.py --plot                       # 5-split summary + figures

Both tables are built by the SAME code as the results (eval_pyr.run_interval / run_rocketpfn); the TabPFN
calls are the same too (ours: 8 members x 1 estimator, all features; Rocket: TabPFN default, auto-scaled).
Three checks (static columns left out of 1 and 2, they are the same for both):
 1) each column alone -> AUROC on the train rows (direction-free max(a, 1-a); NaN rows skipped)
 2) column-to-column Spearman (pairwise complete, 4000 train rows): redundancy, effective rank
 3) test -> train attention inside TabPFN-3 (ICL layers, all heads): how much attention each test
    patient puts on POSITIVE train patients. Recomputed from q/k (the fast kernel does not return weights).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
OUT = ROOT / "results" / "table_analysis"

ARGS = {"ours": ["--method", "interval", "--iv-gpu", "--iv-k", "256", "--iv-members", "8", "--iv-estimators", "1"],
        "rocket": ["--method", "rocketpfn", "--rocket-no-norm", "--rocket-masked", "--groups", "1"]}

# ---------------------------------------------------------------- attention recorder (TabPFN-3 hooks)
REC: dict = {"on": False}


def install_hooks():
    import torch
    from tabpfn.architectures import tabpfn_v3 as V
    of, oa = V.TabPFNV3.forward, V.ICLAttention.forward

    def fwd(self, x, y, **k):
        if not REC["on"]:
            return of(self, x, y, **k)
        yy = y["main"] if isinstance(y, dict) else y
        yy = yy.reshape(yy.shape[0]).long()
        cls, cnt = torch.unique(yy, return_counts=True)
        REC["ypos"] = (yy == cls[cnt.argmin()]).float()  # positive = minority class (binary P12 / P19)
        REC["layers"] = []
        out = of(self, x, y, **k)
        REC["calls"].append(dict(ypos=REC["ypos"].cpu().numpy().astype(bool), layers=REC["layers"]))
        return out

    def icl(self, x, single_eval_pos, **k):
        out = oa(self, x, single_eval_pos, **k)
        N = single_eval_pos
        if not REC["on"] or k.get("cached_kv") is not None or not N or x.shape[1] <= N:
            return out
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            x = x.to(self.q_projection.weight.dtype)  # fp32 maths (weights are fp32; autocast off)
            B, R, _ = x.shape
            H, D = self.num_heads, self.head_dim
            q = self.q_projection(x[:, N:]).view(B, R - N, H, D)
            kk = self.k_projection(x[:, :N]).view(B, N, self.num_kv_heads, D)
            if self.num_kv_heads_test is not None:  # test rows use fewer KV heads (as in ICLAttention)
                kk = kk[:, :, :self.num_kv_heads_test]
            if self.softmax_scaling_layer is not None:
                q = self.softmax_scaling_layer(q, N)
            q = q.permute(0, 2, 1, 3).float()  # (B, H, T, D)
            kk = kk.permute(0, 2, 1, 3).float().repeat_interleave(H // kk.shape[2], dim=1)  # (B, H, N, D)
            yp = REC["ypos"]
            pos, ent, keep = [], [], []
            sel = REC["sel"]
            for a in range(0, R - N, 256):
                w = torch.softmax(q[:, :, a:a + 256] @ kk.transpose(-1, -2) * D ** -0.5, -1)  # (B, H, t, N)
                pos.append(w @ yp)
                ent.append(-(w * torch.log(w.clamp_min(1e-30))).sum(-1))
                s = sel[(sel >= a) & (sel < a + 256)] - a
                if len(s):
                    keep.append(w[:, :, s].mean(1))  # head-average, (B, s, N)
            REC["layers"].append(dict(pos=torch.cat(pos, -1)[0].cpu().numpy().astype(np.float32),  # (H, T)
                                      ent=torch.cat(ent, -1)[0].cpu().numpy().astype(np.float32),
                                      w=torch.cat(keep, 1)[0].cpu().numpy().astype(np.float16) if keep else None))
        return out

    V.TabPFNV3.forward, V.ICLAttention.forward = fwd, icl


class Capture:
    """Wraps a TabPFNClassifier: keeps the tables it is fitted / asked on, records attention in predict."""
    log: list = []

    def __init__(self, clf):
        self.clf = clf

    def fit(self, X, y):
        self.Xtr = X
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X):
        REC.update(on=True, calls=[])
        try:
            p = self.clf.predict_proba(X)
        finally:
            REC["on"] = False
        Capture.log.append(dict(Ftr=self.Xtr, Fte=X, calls=REC["calls"], n_est=int(self.clf.n_estimators_)))
        return p

    def __getattr__(self, k):
        return getattr(self.clf, k)


# ---------------------------------------------------------------- checks 1 and 2
def col_auroc(F, y):
    from sklearn.metrics import roc_auc_score
    a = np.full(F.shape[1], np.nan)
    for j in range(F.shape[1]):
        m = np.isfinite(F[:, j])
        yj = y[m]
        if yj.sum() >= 20 and (~yj.astype(bool)).sum() >= 20 and np.ptp(F[m, j]) > 0:
            a[j] = roc_auc_score(yj, F[m, j])
    return a


def spearman(F):
    """Pairwise-complete Spearman (column ranks, NaN kept) for all column pairs; pairs < 30 rows -> NaN."""
    import pandas as pd
    import torch
    Rk = torch.tensor(pd.DataFrame(F).rank().to_numpy(np.float64), device="cuda" if torch.cuda.is_available() else "cpu")
    M = torch.isfinite(Rk).double()
    X = torch.nan_to_num(Rk)
    n = M.T @ M
    sx, sy = X.T @ M, M.T @ X
    sxx, syy, sxy = (X * X).T @ M, M.T @ (X * X), X.T @ X
    cov = n * sxy - sx * sy
    r = cov / torch.sqrt((n * sxx - sx ** 2).clamp_min(1e-12) * (n * syy - sy ** 2).clamp_min(1e-12))
    r[n < 30] = float("nan")
    return r.clamp(-1, 1).cpu().numpy().astype(np.float32)


def corr_summary(r):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    p = r.shape[0]
    a = np.abs(r[np.triu_indices(p, 1)])
    ok = a[np.isfinite(a)]
    R0 = np.nan_to_num(r)
    np.fill_diagonal(R0, 1)
    ev = np.clip(np.linalg.eigvalsh(R0.astype(np.float64)), 0, None)
    D = 1 - np.abs(R0)
    np.fill_diagonal(D, 0)
    groups = fcluster(linkage(squareform(D, checks=False), "average"), 0.1, "distance")  # |r| >= 0.9 groups
    return dict(cols=p, mean_abs_r=ok.mean(), share_r90=(ok > 0.9).mean(), share_r99=(ok > 0.99).mean(),
                eff_rank=ev.sum() ** 2 / (ev ** 2).sum(), groups_r90=len(np.unique(groups)),
                pairs_valid=len(ok) / len(a))


# ---------------------------------------------------------------- one split
def one_split(ds, split):
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    import eval_pyr
    from eval_raindrop import npz_path
    from eval_raindrop_p12 import eval_pyr_args

    install_hooks()
    orig_tabpfn = eval_pyr.tabpfn
    eval_pyr.tabpfn = lambda *a, **k: Capture(orig_tabpfn(*a, **k))
    d = np.load(npz_path(ds))
    tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    yt = y[te]
    r = np.random.default_rng(split)
    sel = np.sort(np.concatenate([r.choice(np.where(yt == 1)[0], 100, replace=False),
                                  r.choice(np.where(yt == 0)[0], 100, replace=False)]))
    REC["sel"] = torch.tensor(sel, device="cuda")
    sub = r.choice(len(tr), min(4000, len(tr)), replace=False)  # rows for the correlation
    res, summ = {}, []
    for name, argv in ARGS.items():
        sys.argv = [sys.argv[0], "--dataset", "x"] + argv
        ea = eval_pyr_args(eval_pyr)
        ea.static = (S[tr], S[te]) if S.shape[1] else None
        Capture.log = []
        t0 = time.perf_counter()
        info = {}
        run = eval_pyr.run_interval if name == "ours" else eval_pyr.run_rocketpfn
        proba = np.asarray(run(X[tr], y[tr], X[te], ea, info))
        auc, ap = roc_auc_score(yt, proba[:, 1]), average_precision_score(yt, proba[:, 1])
        print(f"[{ds} s{split}] {name}: auroc {auc:.4f} auprc {ap:.4f} ({time.perf_counter() - t0:.0f}s, "
              f"{len(Capture.log)} TabPFN fits)", flush=True)
        ns = S.shape[1]
        tabs = [c["Ftr"][:, :c["Ftr"].shape[1] - ns] for c in Capture.log]  # drop the static columns
        Fall = np.hstack(tabs)
        # 1) each column alone
        ca = col_auroc(Fall, y[tr])
        cf = np.isfinite(Fall).mean(0)
        # 2) correlation: all columns, and the first table alone (what one TabPFN call sees)
        rall = spearman(Fall[sub])
        cs = corr_summary(rall)
        c1 = corr_summary(rall[:tabs[0].shape[1], :tabs[0].shape[1]]) if len(tabs) > 1 else cs
        # 3) attention: per estimator (forward call) -> (layers, heads, T)
        calls = [c for cap in Capture.log for c in cap["calls"]]
        assert all(len(c["layers"]) and c["layers"][0]["pos"].shape[1] == len(te) for c in calls), \
            "expected one forward per estimator with all test rows"
        same_order = all((c["ypos"] == (y[tr] == 1)).all() for c in calls)
        pos = np.stack([[L["pos"] for L in c["layers"]] for c in calls])  # (E, L, H, T)
        ent = np.stack([[L["ent"] for L in c["layers"]] for c in calls])
        w_last = np.mean([c["layers"][-1]["w"].astype(np.float32) for c in calls], 0)  # (200, N)
        pm = pos.mean((0, 2))  # (L, T) ensemble + head average
        lay_auc = np.array([roc_auc_score(yt, pm[l]) for l in range(len(pm))])
        base = (y[tr] == 1).mean()
        last = pm[-1]
        a = dict(attn_auc_last=lay_auc[-1], attn_auc_best=lay_auc.max(), attn_best_layer=int(lay_auc.argmax()),
                 pos_mass_pos=last[yt == 1].mean(), pos_mass_neg=last[yt == 0].mean(), base_rate=base,
                 lift_pos=last[yt == 1].mean() / base, eff_neighbors_last=np.exp(ent[:, -1]).mean(),
                 n_estimators=len(calls), train_order_kept=same_order)
        row = dict(dataset=ds, split=split, method=name, auroc=auc, auprc=ap,
                   col_auc_median=np.nanmedian(np.maximum(ca, 1 - ca)),
                   col_auc_p90=np.nanpercentile(np.maximum(ca, 1 - ca), 90),
                   col_auc_max=np.nanmax(np.maximum(ca, 1 - ca)),
                   col_auc_ge60=np.nanmean(np.maximum(ca, 1 - ca) >= 0.6),
                   col_auc_ge70=np.nanmean(np.maximum(ca, 1 - ca) >= 0.7),
                   col_valid=np.isfinite(ca).mean(), col_fill=cf.mean(),
                   **{f"corr_{k}": v for k, v in cs.items()}, **{f"corr1_{k}": v for k, v in c1.items()}, **a)
        summ.append(row)
        print("   " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                               if k not in ("dataset", "split", "method")), flush=True)
        pick = r.choice(Fall.shape[1], min(300, Fall.shape[1]), replace=False)
        res[name] = dict(col_auc=ca.astype(np.float32), col_fill=cf.astype(np.float32),
                         corr_sub=rall[np.ix_(pick, pick)], layer_auc=lay_auc.astype(np.float32),
                         pos_mass=pos.mean((0, 2)).astype(np.float32), head_pos=pos.mean(0)[-1].astype(np.float32),
                         w_last=w_last.astype(np.float16), proba=proba[:, 1].astype(np.float32))
        Capture.log = []
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{ds.lower()}_s{split}.npz", yt=yt, ytr=y[tr], sel=sel,
                        **{f"{m}__{k}": v for m, dd in res.items() for k, v in dd.items()})
    import pandas as pd
    f = OUT / "summary.csv"
    pd.DataFrame(summ).to_csv(f, mode="a", header=not f.exists(), index=False)


# ---------------------------------------------------------------- 5-split summary + figures
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    s = pd.read_csv(OUT / "summary.csv").drop_duplicates(["dataset", "split", "method"], keep="last")
    keys = ["auroc", "auprc", "col_auc_median", "col_auc_p90", "col_auc_max", "col_auc_ge60", "col_fill",
            "corr_mean_abs_r", "corr_share_r90", "corr_eff_rank", "corr_groups_r90", "corr_cols",
            "corr1_mean_abs_r", "corr1_eff_rank", "attn_auc_last", "attn_auc_best", "pos_mass_pos",
            "pos_mass_neg", "lift_pos", "eff_neighbors_last", "n_estimators"]
    g = s.groupby(["dataset", "method"])[keys]
    tab = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    tab["splits"] = s.groupby(["dataset", "method"]).split.nunique()
    print(tab.T.to_string())
    tab.T.to_csv(OUT / "summary_5splits.csv")
    for ds in s.dataset.unique():
        z = np.load(OUT / f"{ds.lower()}_s1.npz")
        fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
        for m, c in (("ours", "#1f77b4"), ("rocket", "#d62728")):
            a = z[f"{m}__col_auc"]
            ax[0, 0].hist(np.maximum(a, 1 - a)[np.isfinite(a)], 50, range=(0.5, 0.85), alpha=0.55, color=c,
                          density=True, label=f"{m} ({np.isfinite(a).sum()} cols)")
            ax[0, 1].plot(z[f"{m}__layer_auc"], color=c, label=m, marker="o", ms=3)
        ax[0, 0].set(title="1) each column alone: AUROC (train)", xlabel="AUROC (direction-free)")
        ax[0, 0].legend()
        ax[0, 1].set(title="3) attention to positive train rows -> AUROC, per layer",
                     xlabel="ICL layer", ylabel="AUROC of attention mass")
        ax[0, 1].legend()
        for j, m in enumerate(("ours", "rocket")):
            from scipy.cluster.hierarchy import leaves_list, linkage
            from scipy.spatial.distance import squareform
            R = np.abs(np.nan_to_num(z[f"{m}__corr_sub"]))
            np.fill_diagonal(R, 1)
            o = leaves_list(linkage(squareform(1 - R, checks=False), "average"))
            im = ax[1, j].imshow(R[np.ix_(o, o)], vmin=0, vmax=1, cmap="viridis")
            ax[1, j].set(title=f"2) |Spearman|, 300 random columns: {m}")
        fig.colorbar(im, ax=ax[1, :2], shrink=0.7)
        # attention heatmap: 200 test patients (100 neg, then 100 pos) x train patients sorted by label, binned
        ytr, yt, sel = z["ytr"], z["yt"], z["sel"]
        order = np.argsort(ytr, kind="stable")
        rows = np.argsort(yt[sel], kind="stable")
        edges = np.linspace(0, len(ytr), 121).astype(int)
        for k, m in enumerate(("ours", "rocket")):
            W = z[f"{m}__w_last"].astype(np.float32)[rows][:, order] * len(ytr)  # 1 = uniform attention
            Wb = np.stack([W[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
            axk = ax[0, 2] if k == 0 else ax[1, 2]
            im2 = axk.imshow(np.log2(np.clip(Wb, 1 / 16, 16)), aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4)
            npos = (ytr == 1).sum() / len(ytr) * 120
            axk.axvline(120 - npos - 0.5, color="k", lw=1)
            axk.axhline(99.5, color="k", lw=1)
            axk.set(title=f"3) last-layer attention, {m}: test (neg | pos) -> train (neg | pos)",
                    xlabel="train patients sorted by label (binned)", ylabel="test patients")
        fig.colorbar(im2, ax=ax[:, 2], shrink=0.6, label="log2(attention / uniform)")
        fig.suptitle(f"{ds} split 1: ours 256-8-1 vs RocketPFN masked g1")
        fig.savefig(OUT / f"{ds.lower()}_tables.png", dpi=110, bbox_inches="tight")
        print("saved", OUT / f"{ds.lower()}_tables.png")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"])
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    if a.plot:
        plot()
    else:
        one_split(a.dataset, a.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
