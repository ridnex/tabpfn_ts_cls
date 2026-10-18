"""Compare a UCR run (92 datasets x 30 resamples) against earlier models.

Per-dataset mean over resamples, then mean over datasets. Paired wins/losses
use datasets present in both runs.

    python scripts/stage0_report.py results/ucr_stage0_512
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABPFN = Path("/ibex/user/zharkyy/TabPFN/results")
REFS = {
    "flat": [str(TABPFN / "flatpfn/resample_*.csv")],
    "stage1b_w32": [str(ROOT / "results/ucr_phaseB.csv"),
                    str(ROOT / "results/ucr_phaseB_30/resample_*.csv")],
    "rocketpfn": [str(TABPFN / "rocketpfn/resample_*.csv")],
}


def load(patterns):
    acc, fails = defaultdict(dict), set()
    for pat in patterns:
        for f in glob.glob(pat):
            for r in csv.DictReader(open(f)):
                if r.get("accuracy"):
                    acc[r["dataset"]][int(r["resample"])] = float(r["accuracy"])
                else:
                    fails.add(r["dataset"])
    return {d: float(np.mean(list(v.values()))) for d, v in acc.items()}, acc, fails


def main():
    run = Path(sys.argv[1])
    ours, raw, fails = load([str(run / "resample_*.csv")])
    n_res = sorted({len(v) for v in raw.values()})
    lines = [f"# {run.name}", "",
             f"datasets={len(ours)}  resamples per dataset={n_res}  failed={sorted(fails - set(ours))}",
             "", f"**{run.name}: mean acc {np.mean(list(ours.values())):.4f}**", "",
             "| vs | common | theirs | ours | Δ | win | loss | tie |", "|---|---|---|---|---|---|---|---|"]
    summary = {"mean_accuracy": float(np.mean(list(ours.values()))), "datasets": len(ours)}
    for name, pats in REFS.items():
        _, ref_raw, _ = load(pats)  # matched: only the resamples this run has per dataset
        ref = {d: float(np.mean([v[r] for r in raw[d] if r in v])) for d, v in ref_raw.items()
               if d in raw and any(r in v for r in raw[d])}
        common = sorted(set(ours) & set(ref))
        if not common:
            continue
        o = np.array([ours[d] for d in common])
        t = np.array([ref[d] for d in common])
        w, l = int((o > t).sum()), int((o < t).sum())
        lines.append(f"| {name} | {len(common)} | {t.mean():.4f} | {o.mean():.4f} | "
                     f"{o.mean() - t.mean():+.4f} | {w} | {l} | {len(common) - w - l} |")
        diff = sorted(zip(o - t, common))
        summary[name] = {"common": len(common), "theirs": float(t.mean()), "ours": float(o.mean()),
                         "wins": w, "losses": l,
                         "worst": [(d, round(float(v), 3)) for v, d in diff[:5]],
                         "best": [(d, round(float(v), 3)) for v, d in diff[-5:]]}
    for name in REFS:
        if name in summary:
            lines += ["", f"vs {name} worst: {summary[name]['worst']}",
                      f"vs {name} best:  {summary[name]['best']}"]
    text = "\n".join(lines)
    (run / "report.md").write_text(text + "\n")
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(text)


if __name__ == "__main__":
    main()
