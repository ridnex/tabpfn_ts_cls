"""Exp 2: look inside the default table (ours 256-8-1: 8 members x 256 random questions + static).

    python scripts/table_analysis.py --dataset P12 --split 1

For every member: the same questions as eval_pyr.run_interval (seed i, 7 base stats), answers on the
GPU (NaN kept), static appended -> the exact 265-column (P12) / 262 (P19) table TabPFN sees.
Every column is labelled: member, sensor, window [start, end) in slots, window length, stat (static = "static").

Outputs in results/table_analysis/<ds>_s<split>/:
  table.npz        Ftr / Fte per member (m0_tr, m0_te, ...), ytr, yte
  columns.csv      one row per column of every member: labels + missing share (train) + label correlation
                   (Spearman on observed rows) + missing-vs-label correlation + mean |SHAP| (XGBoost, test)
  corr_all_m0.csv  member 0: Spearman between columns (+ label), pairwise complete, >= --min-pairs shared rows
  corr_full_m0.csv member 0: same on the columns with no missing value only (+ label)
  summary.txt      missingness, correlation and SHAP summaries (by sensor / stat / window length)
SHAP = XGBoost's own TreeSHAP (pred_contribs), XGBoost 100 trees depth 5 lr 0.1 (as eval_stats.py),
one model per member, NaN handled natively.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.model.intervals import STATS, sample_questions  # noqa: E402

PP = ROOT / "data"
NAMES = {
    "P12": (PP / "raindrop_p12/raw/P12data/processed_data/ts_params.npy",
            PP / "raindrop_p12/raw/P12data/processed_data/extended_static_params.npy",
            PP / "raindrop_p12/p12_raindrop.npz"),
    "P19": (PP / "raindrop_p19/raw/P19data/processed_data/labels_ts.npy",
            PP / "raindrop_p19/raw/P19data/processed_data/labels_demogr.npy",
            PP / "raindrop_p19/p19_raindrop.npz"),
}


def spearman(F: np.ndarray, min_pairs: int) -> np.ndarray:
    """Spearman between all columns, pairwise complete (rows where both are observed)."""
    return pd.DataFrame(F).corr(method="spearman", min_periods=min_pairs).to_numpy()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--min-pairs", type=int, default=100)
    p.add_argument("--hi", type=float, default=0.9, help="|r| above this = 'highly correlated' pair")
    a = p.parse_args()

    import torch
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    from tsfm.model.intervals_gpu import IntervalGPU

    fn_ts, fn_st, fn_npz = NAMES[a.dataset]
    sens = [str(s) for s in np.load(fn_ts, allow_pickle=True)]
    stat_names = [str(s) for s in np.load(fn_st, allow_pickle=True)]
    d = np.load(fn_npz)
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    X, y, S = d["X"], d["y"], d["static"]
    C, L = X.shape[1:]
    sens = sens[:C]  # P19 names end with SepsisLabel (not a sensor)
    out = ROOT / "results" / "table_analysis" / f"{a.dataset.lower()}_s{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Gtr, Gte = IntervalGPU(X[tr], device=dev), IntervalGPU(X[te], device=dev)
    ytr, yte = y[tr].astype(int), y[te].astype(int)

    tables, rows = {"ytr": ytr, "yte": yte}, []
    for i in range(a.members):
        q = sample_questions(C, L, a.k, np.random.default_rng(i), len(STATS))  # = eval_pyr member i, seed 0
        Ftr = np.hstack([Gtr.features(q), S[tr]]).astype(np.float32)
        Fte = np.hstack([Gte.features(q), S[te]]).astype(np.float32)
        tables[f"m{i}_tr"], tables[f"m{i}_te"] = Ftr, Fte
        ns = S.shape[1]
        meta = pd.DataFrame(dict(
            member=i, col=np.arange(Ftr.shape[1]),
            sensor=[sens[c] for c in q[0]] + stat_names[:ns],
            stat=[STATS[s] for s in q[3]] + ["static"] * ns,
            start=list(q[1]) + [-1] * ns, end=list(q[2]) + [-1] * ns))
        meta["win_len"] = np.where(meta.stat == "static", -1, meta.end - meta.start)
        miss = np.isnan(Ftr)
        meta["missing_tr"] = miss.mean(0)
        meta["missing_te"] = np.isnan(Fte).mean(0)
        # label correlation on the observed rows; and does "is missing" itself predict the label?
        lab, mlab = [], []
        for j in range(Ftr.shape[1]):
            o = ~miss[:, j]
            ok = o.sum() >= a.min_pairs and np.unique(Ftr[o, j]).size > 1 and np.unique(ytr[o]).size > 1
            lab.append(pd.Series(Ftr[o, j]).corr(pd.Series(ytr[o]), method="spearman") if ok else np.nan)
            mlab.append(np.corrcoef(miss[:, j], ytr)[0, 1] if 0 < miss[:, j].mean() < 1 else np.nan)
        meta["label_corr"], meta["missing_label_corr"] = lab, mlab
        # XGBoost + TreeSHAP (test rows), NaN native
        m = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist",
                              n_jobs=6, random_state=0).fit(Ftr, ytr)
        meta["xgb_auroc_member"] = roc_auc_score(yte, m.predict_proba(Fte)[:, 1])
        sh = m.get_booster().predict(xgb.DMatrix(Fte), pred_contribs=True)[:, :-1]  # last = bias
        meta["shap_mean_abs"] = np.abs(sh).mean(0)
        rows.append(meta)
        print(f"member {i}: cols {Ftr.shape[1]} nan {miss.mean():.3f} "
              f"xgb AUROC {meta.xgb_auroc_member.iloc[0]:.4f}", flush=True)
    np.savez_compressed(out / "table.npz", **tables)
    cols = pd.concat(rows, ignore_index=True)
    cols.to_csv(out / "columns.csv", index=False)

    # ---- correlations on member 0 (+ label as last column)
    m0 = cols[cols.member == 0].reset_index(drop=True)
    lab0 = [f"{r.sensor}|{r.stat}|{r.start}-{r.end}" if r.stat != "static" else f"{r.sensor}|static"
            for r in m0.itertuples()] + ["LABEL"]
    F0 = np.hstack([tables["m0_tr"], ytr[:, None].astype(np.float32)])
    R = spearman(F0, a.min_pairs)
    pd.DataFrame(R, index=lab0, columns=lab0).to_csv(out / "corr_all_m0.csv", float_format="%.4f")
    full = np.flatnonzero(~np.isnan(tables["m0_tr"]).any(0))
    fl = list(full) + [F0.shape[1] - 1]
    Rf = spearman(F0[:, fl], a.min_pairs)
    pd.DataFrame(Rf, index=[lab0[j] for j in fl], columns=[lab0[j] for j in fl]).to_csv(
        out / "corr_full_m0.csv", float_format="%.4f")

    # ---- summary
    L_ = []
    w = L_.append
    nq = cols[cols.stat != "static"]
    w(f"{a.dataset} split {a.split}: train {len(tr)} test {len(te)}, {a.members} members x "
      f"({a.k} questions + {S.shape[1]} static)")
    w("\n== Missingness (train, all members)")
    per_m = cols.groupby("member").agg(cols_with_missing=("missing_tr", lambda v: int((v > 0).sum())),
                                       n_cols=("missing_tr", "size"), mean_missing=("missing_tr", "mean"))
    w(per_m.round(3).to_string())
    w(f"share of cells missing (all members): {cols.missing_tr.mean():.3f}")
    bins = [-0.001, 0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    w("columns by missing share:\n" + pd.cut(cols.missing_tr, bins).value_counts().sort_index().to_string())
    w("mean missing by stat:\n" + nq.groupby("stat").missing_tr.mean().round(3).to_string())
    w("mean missing by sensor:\n" + nq.groupby("sensor").missing_tr.mean().sort_values().round(3).to_string())

    w("\n== Correlation, member 0 (Spearman, pairwise complete, >= %d shared rows)" % a.min_pairs)
    nf = R.shape[0] - 1
    iu = np.triu_indices(nf, 1)
    r = R[:nf, :nf][iu]
    w(f"pairs: {len(r)}, undefined (too few shared rows / constant): {np.isnan(r).sum()}")
    rv = np.abs(r[~np.isnan(r)])
    w(f"|r| mean {rv.mean():.3f}, median {np.median(rv):.3f}, share |r|>{a.hi}: {(rv > a.hi).mean():.3f}, "
      f"share |r|>0.5: {(rv > 0.5).mean():.3f}")
    same_s = (m0.sensor.values[:, None] == m0.sensor.values[None])[iu]
    same_t = (m0.stat.values[:, None] == m0.stat.values[None])[iu]
    for nm, sel in (("same sensor", same_s), ("diff sensor", ~same_s),
                    ("same sensor + same stat", same_s & same_t), ("same sensor, diff stat", same_s & ~same_t)):
        v = np.abs(r[sel]); v = v[~np.isnan(v)]
        w(f"  {nm:26s} pairs {len(v):6d}  mean |r| {v.mean():.3f}  share |r|>{a.hi} {(v > a.hi).mean():.3f}")
    st = m0.stat.values
    w("mean |r| between stats (same sensor only):")
    tab = pd.DataFrame(index=list(STATS), columns=list(STATS), dtype=float)
    for s1 in STATS:
        for s2 in STATS:
            sel = same_s & (((st[iu[0]] == s1) & (st[iu[1]] == s2)) | ((st[iu[0]] == s2) & (st[iu[1]] == s1)))
            v = np.abs(r[sel]); v = v[~np.isnan(v)]
            tab.loc[s1, s2] = v.mean() if len(v) else np.nan
    w(tab.round(2).to_string())
    w(f"full columns (no missing): {len(full)} of {nf} -> " + ", ".join(lab0[j] for j in full[:40])
      + (" ..." if len(full) > 40 else ""))
    rf = Rf[:-1, :-1][np.triu_indices(len(full), 1)]
    if len(rf):
        w(f"  full-columns |r| mean {np.nanmean(np.abs(rf)):.3f}, share |r|>{a.hi}: {np.nanmean(np.abs(rf) > a.hi):.3f}")
    lr = pd.Series(R[-1, :-1], index=lab0[:-1])
    w("top 15 |label corr| (all columns, member 0):\n" + lr.reindex(lr.abs().sort_values(ascending=False).index)
      .head(15).round(3).to_string())
    w("top 10 |missing-vs-label corr| (all members):\n" + cols.reindex(
        cols.missing_label_corr.abs().sort_values(ascending=False).index).head(10)[
        ["member", "sensor", "stat", "start", "end", "missing_tr", "missing_label_corr"]].round(3).to_string())

    w("\n== XGBoost SHAP (mean |SHAP| on test, summed over columns, averaged over members)")
    w("XGBoost AUROC per member: " + " ".join(f"{v:.4f}" for v in cols.groupby("member").xgb_auroc_member.first()))
    tot = cols.shap_mean_abs.sum()
    cols["win_bin"] = np.where(cols.stat == "static", "static",
                               pd.cut(cols.win_len, [0, L / 16, L / 4, L / 2, L + 1],
                                      labels=["<L/16", "L/16-L/4", "L/4-L/2", ">L/2"]).astype(str))
    for g in ("stat", "sensor", "win_bin"):
        t = cols.groupby(g).agg(share=("shap_mean_abs", lambda v: v.sum() / tot), n_cols=("col", "size"))
        t["per_col"] = t.share / t.n_cols * len(cols)  # > 1 = more than an average column
        w(f"by {g} (share of total |SHAP|):\n" + t.sort_values("share", ascending=False).round(3).to_string())
    w("top 20 columns:\n" + cols.sort_values("shap_mean_abs", ascending=False).head(20)[
        ["member", "sensor", "stat", "start", "end", "missing_tr", "label_corr", "shap_mean_abs"]].round(4)
      .to_string())
    (out / "summary.txt").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))
    print(f"[ok] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
