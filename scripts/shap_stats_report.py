"""Report for Experiment 2 (Shapley values of the 7 statistic groups) -> results/shap_stats/report.md.

Per dataset: mean |SHAP| of the explained probability and mean Shapley value of the log loss per statistic
(mean ± std over the 5 splits; each split = mean over its 500 test rows), columns per statistic, and the checks
(additivity error; full-table test metrics vs the seed-0 rows in results/raindrop_<ds>.csv, read-only).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "shap_stats"
STATS = ("mean", "std", "min", "max", "last", "slope", "count")
TARGET = {"P12": "P(death)", "P19": "P(sepsis)", "PAM": "P(class predicted from the full table)"}


def ref_rows(ds):
    """Seed-0 256-8-1 'all' rows (stat_set job) per split, for the full-table check."""
    out = {}
    with open(ROOT / "results" / f"raindrop_{ds.lower()}.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("method") == "interval_k256_m8e1_gpu_setall_v100":
                out[int(r["split"])] = r
    return out


def main() -> int:
    out = ["# Experiment 2: Shapley values of the 7 statistics (ours 256-8-1)", "",
           "Players = the 7 statistic groups (static columns never hidden). Hidden group = its columns replaced together "
           "by one training row's values, averaged over 10 training rows per test row; exact Shapley over 128 sets; "
           "8 members averaged; 500 random test rows per split. Values: mean over test rows per split, then "
           "mean ± std over the 5 splits. **Loss Shapley** < 0 means the statistic lowers the log loss (helps).", ""]
    for ds in ("P12", "P19", "PAM"):
        f = DIR / f"{ds.lower()}.csv"
        if not f.exists():
            out += [f"## {ds}", "", "no results yet", ""]
            continue
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        st = [r for r in rows if r["row"] == "stat"]
        ck = {int(r["split"]): r for r in rows if r["row"] == "check"}
        splits = sorted(ck)
        out += [f"## {ds}: explains {TARGET[ds]} ({len(splits)} splits)", "",
                "| statistic | columns | mean abs SHAP | loss Shapley |", "|---|---|---|---|"]
        for s in STATS:
            g = {k: np.array([float(r[k]) for r in st if r["stat"] == s and int(r["split"]) in ck])
                 for k in ("n_cols", "mean_abs_shap", "mean_loss_shap")}
            out.append(f"| {s} | {g['n_cols'].mean():.1f} | {g['mean_abs_shap'].mean():.4f} ± {g['mean_abs_shap'].std(ddof=1) if len(splits) > 1 else 0:.4f}"
                       f" | {g['mean_loss_shap'].mean():+.4f} ± {g['mean_loss_shap'].std(ddof=1) if len(splits) > 1 else 0:.4f} |")
        ref = ref_rows(ds)
        mk = ["test_auroc", "test_auprc"] if ds != "PAM" else ["test_accuracy", "test_f1"]
        rk = [m[5:] for m in mk]
        out += ["", "**Checks.**", "",
                f"- max additivity error (sum of SHAP − (full − baseline)): {max(float(ck[s]['max_additivity_err']) for s in splits):.2e}",
                f"- mean explained value, all groups hidden (baseline) / all visible (full): "
                f"{np.mean([float(ck[s]['base']) for s in splits]):.4f} / {np.mean([float(ck[s]['full']) for s in splits]):.4f}",
                "- full-table test metrics, this model vs the seed-0 run of the stat study (should match):"]
        for s in splits:
            mine = " ".join(f"{float(ck[s][m]) * 100:.2f}" for m in mk)
            theirs = " ".join(f"{float(ref[s][m]) * 100:.2f}" for m in rk) if s in ref else "n/a"
            out.append(f"  - split {s}: {mine} vs {theirs} ({'/'.join(rk)})")
        out.append("")
    (DIR).mkdir(parents=True, exist_ok=True)
    (DIR / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
