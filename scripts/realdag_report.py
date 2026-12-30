"""Merge results/realdag_parts/*.csv -> results/realdag_all.csv, realdag_dags.csv and results/realdag_report.md.
Works with missing parts (they are listed under Status). Fixed text: results/realdag_notes.md (section 6)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DS = ["P12", "P19", "PAM"]
TABLES = ["R0", "D1", "D2", "B1", "B2", "B3", "B4"]
NAMES = {"R0": "R0 raw points", "D1": "D1 DAG, original", "D2": "D2 DAG, layer-1 selection", "B1": "B1 interval",
         "B2": "B2 interval + mixing", "B3": "B3 scattered", "B4": "B4 scattered + mixing"}
METRICS = {"P12": ["auroc", "auprc"], "P19": ["auroc", "auprc"], "PAM": ["accuracy", "f1"]}
LAB = {"auroc": "AUROC", "auprc": "AUPRC", "accuracy": "Accuracy", "f1": "Macro F1"}
MODELS = ["tabpfn3", "xgboost"]


def ms(v, sign=False):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return "missing"
    s = f"{v.mean():+.1f}" if sign else f"{v.mean():.1f}"
    s += f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else ""
    return s + (f" ({len(v)} splits)" if len(v) < 5 else "")


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parts", default=str(RES / "realdag_parts"))
    p.add_argument("--out", default=str(RES / "realdag_report.md"))
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--dags", type=int, default=20)
    a = p.parse_args()
    parts, M = Path(a.parts), a.members
    files = [f for ds in DS for f in sorted(parts.glob(f"{ds}_s*.csv"))]
    df = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(
        columns=["dataset", "split", "table", "model", "members"])
    df = df.drop_duplicates(["dataset", "split", "table", "model", "members"], keep="last")
    dag_files = [f for ds in DS for f in sorted(parts.glob(f"dag_{ds}_s*.csv"))]
    if (parts / "dag_label.csv").exists():
        dag_files.append(parts / "dag_label.csv")
    dags = pd.concat([pd.read_csv(f) for f in dag_files]).drop_duplicates(
        ["dataset", "split", "kind", "member"], keep="last") if dag_files else pd.DataFrame()
    lab = pd.read_csv(parts / "label.csv").drop_duplicates(["setting", "dag", "model"], keep="last") \
        if (parts / "label.csv").exists() else pd.DataFrame(columns=["setting", "dag", "model", "auroc"])
    if a.out == str(RES / "realdag_report.md"):
        df.to_csv(RES / "realdag_all.csv", index=False)
        dags.to_csv(RES / "realdag_dags.csv", index=False)

    val = {(r.dataset, r.split, r.table, r.model, r.members): r for r in df.itertuples()}

    def get(ds, t, model, metric, m=M):
        m = 1 if t == "R0" else m
        return np.array([100 * getattr(val[k], metric) if (k := (ds, s, t, model, m)) in val else np.nan
                         for s in range(1, 6)])
    gap = lambda ds, t, metric, m=M: get(ds, t, MODELS[0], metric, m) - get(ds, t, MODELS[1], metric, m)  # noqa: E731

    # ---------------------------------------------------------------- 2. label check (computed first: goes on top)
    lrows, verdict = [], []
    for st, nm in (("official", "official random roots"), ("D1_P12", "D1 on P12"), ("D1_PAM", "D1 on PAM")):
        w = lab[lab.setting == st].pivot(index="dag", columns="model", values="auroc")
        if not {"tabpfn3", "xgboost"} <= set(w.columns):
            lrows.append([nm, 0, "missing", "missing", "missing", "", ""])
            verdict.append(f"{nm}: missing")
            continue
        w = w.dropna()
        d = 100 * (w.tabpfn3 - w.xgboost).to_numpy()
        bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lrows.append([nm, len(d), ms_plain(100 * w.tabpfn3), ms_plain(100 * w.xgboost), f"{d.mean():+.2f}",
                      f"[{lo:+.2f}, {hi:+.2f}]", f"{(d > 0).sum()} of {len(d)}"])
        verdict.append(f"{nm}: TabPFN {'clearly wins' if lo > 0 else 'does NOT clearly win'} "
                       f"({d.mean():+.2f} AUROC points, 95% interval {lo:+.2f} to {hi:+.2f})")
    L = ["# Real DAG test: does a DAG table help TabPFN more than XGBoost?", "",
         f"Made {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by scripts/realdag_report.py. All numbers in points (x100).", "",
         "**Label check (can the test see a DAG effect at all?)**", ""] + [f"- {v}" for v in verdict] + [""]

    # ---------------------------------------------------------------- 1. status
    L += ["## 1. Status", ""]
    miss = [(ds, s, t, m) for ds in DS for s in range(1, 6) for t in TABLES for m in MODELS
            if (ds, s, t, m, 1 if t == "R0" else M) not in val]
    tot = len(DS) * 5 * len(TABLES) * len(MODELS)
    n_lab = len(lab)
    L += [f"- Parts A and B: {tot - len(miss)} of {tot} results finished (3 datasets x 5 splits x 7 tables x 2 models).",
          f"- Label check: {n_lab} of {3 * a.dags * 2} fits finished."]
    if miss:
        L.append("- Missing: " + "; ".join(f"{ds} split {s} {t} {m}" for ds, s, t, m in miss))
    else:
        L.append("- Missing in Parts A and B: nothing.")
    L.append("")

    L += ["## 2. Label check", "", "The label is a node of the DAG (split at its train median, official noise on). 1,000 train "
          "and 1,000 test rows, one table per DAG.", ""]
    L += md(["Roots", "DAGs", "TabPFN AUROC", "XGBoost AUROC", "TabPFN - XGBoost", "95% bootstrap interval", "TabPFN better in"], lrows)

    con = connected(lab)
    L += [f"Extra, not in the plan (added after seeing the results, so weaker evidence). In {len({k[1] for k, v in con.items() if not v})} "
          "of the 20 DAGs the official label node has no input at all: block-wise dropout leaves the last node outside every "
          "block and `y_is_effect` picks this node. Its label is pure noise, so no model can win there. The same results, "
          "split by whether the label node has any path from the roots (this uses the graph only, not the scores):", ""]
    ex = []
    for st, nm in (("official", "official random roots"), ("D1_P12", "D1 on P12"), ("D1_PAM", "D1 on PAM")):
        w = lab[lab.setting == st].pivot(index="dag", columns="model", values="auroc")
        if not {"tabpfn3", "xgboost"} <= set(w.columns):
            continue
        w = 100 * w.dropna()
        is_c = np.array([con[(st, i)] for i in w.index])
        for lbl, q in (("connected", w[is_c]), ("no input (noise)", w[~is_c])):
            if len(q):
                d = (q.tabpfn3 - q.xgboost).to_numpy()
                lo, hi = np.percentile(np.random.default_rng(0).choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
                ex.append([nm, lbl, len(q), ms_plain(q.tabpfn3), ms_plain(q.xgboost), f"{d.mean():+.2f}",
                           f"[{lo:+.2f}, {hi:+.2f}]", f"{(d > 0).sum()} of {len(d)}"])
    L += md(["Roots", "Label node", "DAGs", "TabPFN AUROC", "XGBoost AUROC", "TabPFN - XGBoost", "95% bootstrap interval",
             "TabPFN better in"], ex)

    L += ["## 3. Results", "", f"Mean ± std over 5 splits. R0 is one table; the others average {M} members.", ""]
    for ds in DS:
        L += [f"### {ds}", ""]
        head = ["Table"]
        for me in METRICS[ds]:
            head += [f"{LAB[me]} TabPFN", f"{LAB[me]} XGBoost", f"{LAB[me]} TabPFN - XGBoost"]
        rows = []
        for t in TABLES:
            r = [NAMES[t]]
            for me in METRICS[ds]:
                r += [ms(get(ds, t, MODELS[0], me)), ms(get(ds, t, MODELS[1], me)), ms(gap(ds, t, me), True)]
            rows.append(r)
        L += md(head, rows)

    # ---------------------------------------------------------------- 4. paired differences
    L += ["## 4. Paired differences per split", "", "\"Positive\" = number of splits above 0. The last column only compares the "
          "mean with the std of the 5 differences: \"within noise\" means |mean| <= std. It is not a significance test.", ""]

    def line(name, ds, me, v):
        ok = v[np.isfinite(v)]
        cells = [f"{x:+.1f}" if np.isfinite(x) else "-" for x in v]
        if len(ok) < 2:
            return [name, ds, LAB[me], *cells, "missing", "", ""]
        return [name, ds, LAB[me], *cells, f"{ok.mean():+.1f} ± {ok.std(ddof=1):.1f}", f"{(ok > 0).sum()} of {len(ok)}",
                "within noise" if abs(ok.mean()) <= ok.std(ddof=1) else "larger than the std"]
    H = ["Difference", "Dataset", "Metric", "s1", "s2", "s3", "s4", "s5", "Mean ± std", "Positive", "Size"]
    L += ["### Does the DAG table change the gap? (gap = TabPFN - XGBoost)", ""]
    L += md(H, [line(f"gap {t} - gap R0, {m} member{'s' if m > 1 else ''}", ds, me, gap(ds, t, me, m) - gap(ds, "R0", me))
                for t in ("D1", "D2") for m in (M, 1) for ds in DS for me in METRICS[ds]])
    for title, pairs in (("Does layer-1 selection help? (D2 - D1)", [("D2", "D1")]),
                         ("Does mixing help? (B2 - B1, B4 - B3)", [("B2", "B1"), ("B4", "B3")]),
                         ("Do neighbouring points matter? (B1 - B3, B2 - B4)", [("B1", "B3"), ("B2", "B4")])):
        L += [f"### {title}", ""]
        L += md(["Model"] + H, [[{"tabpfn3": "TabPFN", "xgboost": "XGBoost"}[mo]] + line(
            f"{x} - {y}", ds, me, get(ds, x, mo, me) - get(ds, y, mo, me))
            for x, y in pairs for mo in MODELS for ds in DS for me in METRICS[ds]])

    # ---------------------------------------------------------------- 5. DAG checks
    L += ["## 5. DAG checks", "", "Medians over all DAGs. \"Roots per column\" = roots with a path of non-zero weights to the "
          "column (a value and its flag are 2 roots). \"Values per layer-1 node\" = values with a weight into it (for the "
          "official roots: roots). Saturated = |tanh| > 0.99 (Tanh DAGs only). ReLU zeros = share of zeros after ReLU "
          "(ReLU DAGs only).", ""]
    if len(dags):
        rows = []
        for (ds, kd), g in dags.groupby(["dataset", "kind"], sort=False):
            f = lambda c, q=g: "-" if q[c].dropna().empty else f"{q[c].dropna().median():.2f}"  # noqa: E731
            nm = {"label_official": "official random roots (label check)", "label_D1_P12": "D1 on P12 (label check)",
                  "label_D1_PAM": "D1 on PAM (label check)"}.get(kd, f"{kd} {ds}")
            rows.append([nm, len(g), f"{g.n_roots.median():.0f}", f"{g.roots_median.median():.0f}",
                         f"{g.roots_min.min():.0f} to {g.roots_max.max():.0f}", f"{g.l1_values_median.median():.0f}",
                         f"{g.n_const.mean():.1f} (max {g.n_const.max()})", f("l1_in_std"), f("sat_tanh"), f("relu_zero"),
                         int(g.redraws.sum())])
        L += md(["DAGs", "Number", "Roots", "Roots per column", "Smallest to largest", "Values per layer-1 node",
                 "Constant columns of 256, mean", "Std of layer-1 input", "Saturated", "ReLU zeros", "Redraws"], rows)
        main_d = dags[dags.kind.isin(["D1", "D2"])]
        if len(main_d):
            u = main_d.drop_duplicates(["kind", "member", "seed"])
            L += ["The 8 DAG settings (the same for D1 and D2):", ""]
            L += md(["Member", "Seed", "Activation", "Layers", "Hidden", "Init std", "Block-wise", "In clique"],
                    [[r.member, r.seed, r.activation, r.num_layers, r.hidden, f"{r.init_std:.3g}", r.block_wise, r.in_clique]
                     for r in u[u.kind == "D1"].drop_duplicates(["dataset", "member", "seed"]).drop_duplicates(
                         ["member", "seed"]).sort_values("member").itertuples()])
            tn = int(main_d.test_nonfinite.sum())
            L += [f"Values outside the float32 range in test rows only (set to missing): {tn}.", ""]
    else:
        L += ["missing", ""]
    L += ["## 6. My choices and problems", ""]
    notes = RES / "realdag_notes.md"
    L += [notes.read_text() if notes.exists() else "missing"]
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"[ok] {a.out}: {tot - len(miss)}/{tot} results, label {n_lab}")


def connected(lab):
    """(setting, dag) -> does any root reach the label node? Rebuilds the graphs on CPU (block structure and label
    position do not depend on the device; weight values do, but they are not used)."""
    import eval_realdag as e
    import torch
    roots, out = {"official": None, "D1_P12": 36 * 48 * 2, "D1_PAM": 17 * 600 * 2}, {}
    for st, i, seed in lab[["setting", "dag", "seed"]].drop_duplicates().itertuples(index=False):
        e.seed_all(int(seed))
        d = e.DAG(e.sample_hp(), e.K, "cpu", n_roots=roots[st], rescale=roots[st] is not None)
        _, _, _, iy = d.forward(**(dict(n=2000) if roots[st] is None else dict(roots=torch.zeros(4, roots[st]))))
        R = d.W[0] != 0
        R = R.any(1).float()[:, None]                       # node has at least one root
        for li, W in enumerate(d.W[1:]):
            R = ((W != 0).float() @ R > 0).float()
            if li == iy // d.hidden:
                out[(st, i)] = bool(R[iy % d.hidden, 0])
                break
    return out


def ms_plain(v):
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"


if __name__ == "__main__":
    main()
