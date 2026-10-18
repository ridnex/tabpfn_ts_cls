"""Spread of UCR accuracy over datasets (not just the mean), ours vs flat / RocketPFN / HC2.

Per-dataset accuracy = mean over 30 resamples. HC2 and RocketPFN per-dataset means come
from the RocketPFN report table (TabPFN repo); flat from its resample CSVs.

    python scripts/interval_plot.py [results/ucr_stage0_A512x4_phaseinit_e8] [--name "Ours (A512x4)"]
Writes <run>/intervals.png and <run>/intervals.md.
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TABPFN = Path("/ibex/user/zharkyy/TabPFN")
OURS_C, BASE_C, INK, MUTED, GRID = "#2a78d6", "#8a8984", "#1a1a19", "#5f5e58", "#e6e5e0"


def per_dataset(pattern: str) -> dict[str, float]:
    acc = defaultdict(dict)
    for f in glob.glob(pattern):
        for r in csv.DictReader(open(f)):
            if r.get("accuracy"):
                acc[r["dataset"]][int(r["resample"])] = float(r["accuracy"])
    return {d: float(np.mean(list(v.values()))) for d, v in acc.items()}


def report_table() -> dict[str, dict[str, float]]:
    lines = (TABPFN / "reports/rocketpfn92.md").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("| dataset | type |"))
    hdr = [h.strip() for h in lines[i].strip("|").split("|")]
    out = {"RocketPFN": {}, "HC2": {}}
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        c = [x.strip().strip("*") for x in line.strip("|").split("|")]
        for h in out:
            v = c[hdr.index(h)]
            if v not in ("", "nan", "—"):
                out[h][c[0]] = float(v)
    return out


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of the mean over datasets."""
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="results/ucr_stage0_A512x4_phaseinit_e8")
    p.add_argument("--name", default="Ours (A512x4)")
    args = p.parse_args()
    run = Path(args.run)

    ref = report_table()
    methods = {"Flat TabPFN-3": per_dataset(str(TABPFN / "results/flatpfn/resample_*.csv")),
               "RocketPFN": ref["RocketPFN"], "HC2": ref["HC2"],
               args.name: per_dataset(str(run / "resample_*.csv"))}
    ds = sorted(set.intersection(*(set(v) for v in methods.values())))
    A = {m: np.array([v[d] for d in ds]) for m, v in methods.items()}
    ours = A[args.name]

    # ---- table
    rows = ["| method | mean [95% CI] | median | IQR (25–75%) | 5–95% | min |",
            "|---|---|---|---|---|---|"]
    for m, x in A.items():
        lo, hi = boot_ci(x)
        q = np.percentile(x, [5, 25, 50, 75, 95])
        rows.append(f"| {m} | {x.mean():.4f} [{lo:.4f}, {hi:.4f}] | {q[2]:.4f} | "
                    f"{q[1]:.3f}–{q[3]:.3f} | {q[0]:.3f}–{q[4]:.3f} | {x.min():.3f} |")
    rows += ["", f"Per-dataset difference: {args.name} − baseline (n={len(ds)} datasets)", "",
             "| vs | mean Δ [95% CI] | median Δ | 5–95% Δ | win / tie / loss |", "|---|---|---|---|---|"]
    for m, x in A.items():
        if m == args.name:
            continue
        d = ours - x
        lo, hi = boot_ci(d)
        q = np.percentile(d, [5, 50, 95])
        w, t, l = (d > 1e-9).sum(), (abs(d) <= 1e-9).sum(), (d < -1e-9).sum()
        rows.append(f"| {m} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {q[1]:+.4f} | "
                    f"{q[0]:+.3f} to {q[2]:+.3f} | {w} / {t} / {l} |")
    md = "\n".join(rows)
    (run / "intervals.md").write_text(f"# Accuracy spread over {len(ds)} UCR datasets\n\n{md}\n")
    print(md)

    # ---- figure
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor("#fcfcfb")
    rng = np.random.default_rng(1)

    # (a) spread per method
    names = list(A)
    for i, m in enumerate(names):
        x, c = A[m], OURS_C if m == args.name else BASE_C
        q5, q25, q50, q75, q95 = np.percentile(x, [5, 25, 50, 75, 95])
        a1.vlines(i, q5, q95, color=c, lw=2)
        a1.add_patch(plt.Rectangle((i - 0.18, q25), 0.36, q75 - q25, fc=c, alpha=0.18, ec=c, lw=1.5))
        a1.hlines(q50, i - 0.18, i + 0.18, color=c, lw=2)
        a1.scatter(i + rng.uniform(-0.32, 0.32, len(x)), x, s=9, color=c, alpha=0.35, lw=0, zorder=1)
        lo, hi = boot_ci(x)
        a1.errorbar(i + 0.27, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt="D", ms=6,
                    color=INK, capsize=3, lw=1.5, zorder=4)
        a1.text(i, 1.012, f"{x.mean():.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold",
                color=INK)
    a1.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names])
    a1.set_ylim(min(0.4, min(v.min() for v in A.values()) - 0.02), 1.05)
    a1.set_ylabel("accuracy per dataset (mean of 30 resamples)")
    a1.set_title(f"(a) Spread over {len(ds)} UCR datasets", loc="left", fontweight="bold")
    fig.text(0.01, 0.01, "(a) box = 25–75%, line = median, whisker = 5–95%, dots = datasets, "
            "◆ = mean ± 95% bootstrap CI, number = mean.   "
             "(b) blue = we win, orange = we lose.", fontsize=9, color=MUTED)

    # (b) sorted per-dataset differences vs the 3 baselines
    base = [m for m in names if m != args.name]
    for j, m in enumerate(base):
        d = np.sort(ours - A[m])
        y = np.arange(len(d)) + j * (len(d) + 12)
        cols = np.where(d > 1e-9, OURS_C, np.where(d < -1e-9, "#d95926", GRID))
        a2.barh(y, d, height=0.9, color=cols)
        lo, hi = boot_ci(ours - A[m])
        w, l = (d > 1e-9).sum(), (d < -1e-9).sum()
        a2.text(-0.58, y.mean(), f"vs {m}\nmean Δ {d.mean():+.3f}\n[{lo:+.3f}, {hi:+.3f}]\n"
                f"win {w} / loss {l}", va="center", ha="left", fontsize=10)
    a2.axvline(0, color=INK, lw=1)
    a2.set_xlim(-0.6, max(0.1, max(abs(ours - A[m]).max() for m in base) + 0.02))
    a2.set_yticks([])
    a2.set_xlabel(f"Δ accuracy = {args.name} − baseline   (each bar = 1 dataset, sorted)")
    a2.set_title("(b) Per-dataset difference", loc="left", fontweight="bold")

    for a in (a1, a2):
        a.set_facecolor("#fcfcfb")
        a.grid(axis="x" if a is a2 else "y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(run / "intervals.png", dpi=180, facecolor=fig.get_facecolor())
    print(f"-> {run / 'intervals.png'}  {run / 'intervals.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
