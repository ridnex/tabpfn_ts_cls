"""Report for Experiment 1 (remove one / add one statistic) -> results/stat_choice/report.md.

Per dataset and stat set: the 3 seeds are averaged per split; then mean +- std over the 5 splits, the mean
paired difference to the reference ("all"), and how many of 5 splits improve. Seed 0 of "all" / "no<stat>" is
read (read-only) from results/raindrop_{p12,p19,pam}.csv (tags interval_k256_m8e1_gpu_set<set>_v100).
Seed noise of the reference: its 5-split mean for each seed alone, and the per-split std over the 3 seeds.
All 13 comparisons are listed; no set is picked as "best".
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from stat_choice import SETS  # noqa: E402

DIR = ROOT / "results" / "stat_choice"
METRICS = {"P12": ["auroc", "auprc"], "P19": ["auroc", "auprc"], "PAM": ["accuracy", "f1"]}
NAME = {"auroc": "AUROC", "auprc": "AUPRC", "accuracy": "Accuracy", "f1": "Macro F1"}
SEEDS, SPLITS = (0, 1, 2), (1, 2, 3, 4, 5)


def collect():
    """{(ds, set, seed, split): {metric: value*100}}; also returns the list of failed runs."""
    res, failed = {}, []
    for f in sorted(DIR.glob("*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (r["dataset"], r["set"], int(r["seed"]), int(r["split"]))
                if r["status"] != "ok":
                    failed.append((key, r.get("error", "")))
                    continue
                res[key] = {m: float(r[m]) * 100 for m in METRICS[r["dataset"]]}
    for ds, ms in METRICS.items():  # seed 0 of all / no<stat>: existing rows (read-only)
        with open(ROOT / "results" / f"raindrop_{ds.lower()}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                m = r.get("method") or ""
                if m.startswith("interval_k256_m8e1_gpu_set") and m.endswith("_v100"):
                    s = m[len("interval_k256_m8e1_gpu_set"):-len("_v100")]
                    if s in SETS[:8]:
                        res[(ds, s, 0, int(r["split"]))] = {k: float(r[k]) * 100 for k in ms}
    failed = [(k, e) for k, e in failed if k not in res]  # a later rerun succeeded
    return res, failed


def main() -> int:
    res, failed = collect()
    out = ["# Experiment 1: remove one / add one statistic (ours 256-8-1)", "",
           "5 Raindrop splits, 3 seeds (`--iv-seed` 0/1/2: questions and stat-set draws; TabPFN seed = member). "
           "Seeds averaged per split, then mean ± std over the 5 splits. **Δ** = mean paired difference to *all* "
           "(points), **better** = splits where the set beats *all*. Remove: questions on the dropped statistic get "
           "a random kept one. Add: each question switches to the new statistic with probability 1/8. K = 256 always.", ""]
    missing = []
    for ds, ms in METRICS.items():
        A = {}  # (set, split) -> {metric: seed average}
        for s in SETS:
            for sp in SPLITS:
                have = [res[(ds, s, sd, sp)] for sd in SEEDS if (ds, s, sd, sp) in res]
                if len(have) < len(SEEDS):
                    missing.append(f"{ds} {s} split {sp}: {len(have)}/{len(SEEDS)} seeds")
                if have:
                    A[(s, sp)] = {m: np.mean([h[m] for h in have]) for m in ms}
        out += [f"## {ds}", "", "| set | " + " | ".join(f"{NAME[m]} | Δ | better" for m in ms) + " |",
                "|---|" + "---|---|---|" * len(ms)]
        for s in SETS:
            cells = []
            for m in ms:
                v = np.array([A[(s, sp)][m] if (s, sp) in A else np.nan for sp in SPLITS])
                ref = np.array([A[("all", sp)][m] if ("all", sp) in A else np.nan for sp in SPLITS])
                d = v - ref
                cells.append(f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}")
                cells += ["—", "—"] if s == "all" else [f"{np.nanmean(d):+.2f}", f"{int((d > 0).sum())}/{int(np.isfinite(d).sum())}"]
            out.append(f"| {'**all** (reference)' if s == 'all' else s} | " + " | ".join(cells) + " |")
        out += ["", f"**Seed noise of the reference ({ds}).**", ""]
        for m in ms:
            per_seed = [np.mean([res[(ds, "all", sd, sp)][m] for sp in SPLITS]) if all((ds, "all", sd, sp) in res for sp in SPLITS)
                        else np.nan for sd in SEEDS]
            sd_split = [np.std([res[(ds, "all", sd, sp)][m] for sd in SEEDS], ddof=1) for sp in SPLITS
                        if all((ds, "all", sd, sp) in res for sd in SEEDS)]
            out.append(f"- {NAME[m]}: 5-split mean per seed " + " / ".join(f"{x:.2f}" for x in per_seed) +
                       f" (range {np.nanmax(per_seed) - np.nanmin(per_seed):.2f}); per-split std over the 3 seeds, "
                       f"mean {np.mean(sd_split) if sd_split else np.nan:.2f}, max {np.max(sd_split) if sd_split else np.nan:.2f}")
        out.append("")
    out += ["## Runs", "", f"- failed runs: {len(failed)}" + "".join(f"\n  - {k}: {e}" for k, e in failed),
            f"- incomplete (set, split): {len(missing)}" + "".join(f"\n  - {x}" for x in missing)]
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
