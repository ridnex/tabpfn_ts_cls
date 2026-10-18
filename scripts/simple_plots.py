"""Two simple slide figures over UCR datasets: (1) mean with min-max interval, (2) std.

    python scripts/simple_plots.py [results/ucr_stage0_A512x4_phaseinit_e8]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from interval_plot import BASE_C, GRID, INK, OURS_C, TABPFN, per_dataset, report_table  # noqa: E402

run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/ucr_stage0_A512x4_phaseinit_e8")
ref = report_table()
M = {"Flat TabPFN-3": per_dataset(str(TABPFN / "results/flatpfn/resample_*.csv")),
     "RocketPFN": ref["RocketPFN"], "HC2": ref["HC2"], "Ours": per_dataset(str(run / "resample_*.csv"))}
# Each method over all of its UCR datasets (92; flat TabPFN-3 has 90).
A = {m: np.array(list(v.values())) for m, v in M.items()}
ds = range(92)
cols = [OURS_C if m == "Ours" else BASE_C for m in A]


def style(ax, title):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 1) mean + min-max
fig, ax = plt.subplots(figsize=(7, 4.5))
rng = np.random.default_rng(1)
for i, (m, x) in enumerate(A.items()):
    ax.scatter(i - 0.08 - rng.uniform(0, 0.25, len(x)), x, s=10, color=cols[i], alpha=0.35, lw=0, zorder=1)
    ax.vlines(i, x.min(), x.max(), color=cols[i], lw=3)
    ax.hlines([x.min(), x.max()], i - 0.12, i + 0.12, color=cols[i], lw=3)
    ax.plot(i, x.mean(), "o", ms=11, color=cols[i], mec="white", mew=2)
    ax.text(i + 0.16, x.mean(), f"{x.mean():.3f}", va="center", fontweight="bold", color=INK)
    ax.text(i + 0.16, x.max(), f"{x.max():.2f}", va="center", fontsize=9, color=INK)
    ax.text(i + 0.16, x.min(), f"{x.min():.2f}", va="center", fontsize=9, color=INK)
ax.set_xticks(range(len(A)), list(A))
ax.set_xlim(-0.5, len(A) - 0.3)
ax.set_ylabel("accuracy")
style(ax, "UCR accuracy over 92 datasets")
fig.text(0.01, 0.01, "big dot = mean, line = min–max, small dots = datasets", fontsize=8, color="#5f5e58")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(run / "simple_mean_minmax.png", dpi=180)

# 2) std
fig, ax = plt.subplots(figsize=(7, 4.5))
sd = [x.std(ddof=1) for x in A.values()]
ax.bar(range(len(A)), sd, width=0.55, color=cols)
for i, s in enumerate(sd):
    ax.text(i, s + 0.002, f"{s:.3f}", ha="center", va="bottom", fontweight="bold", color=INK)
ax.set_xticks(range(len(A)), list(A))
ax.set_ylabel("std of accuracy across datasets")
style(ax, f"Std of UCR accuracy over 92 datasets (lower = more even)")
fig.tight_layout()
fig.savefig(run / "simple_std.png", dpi=180)
for m, x in A.items():
    print(f"{m:14s} mean {x.mean():.4f}  min {x.min():.4f}  max {x.max():.4f}  std {x.std(ddof=1):.4f}")

# 3) box + dots
fig, ax = plt.subplots(figsize=(7, 4.8))
rng = np.random.default_rng(1)
for i, (m, x) in enumerate(A.items()):
    c = cols[i]
    q5, q25, q50, q75, q95 = np.percentile(x, [5, 25, 50, 75, 95])
    ax.scatter(i + rng.uniform(-0.28, 0.28, len(x)), x, s=10, color=c, alpha=0.35, lw=0, zorder=1)
    ax.vlines(i, q5, q25, color=c, lw=2)
    ax.vlines(i, q75, q95, color=c, lw=2)
    ax.add_patch(plt.Rectangle((i - 0.2, q25), 0.4, q75 - q25, fc=c, alpha=0.25, ec=c, lw=2, zorder=2))
    ax.hlines(q50, i - 0.2, i + 0.2, color=c, lw=3, zorder=3)
    ax.text(i, 1.02, f"mean {x.mean():.3f}", ha="center", va="bottom", fontweight="bold", color=INK)
ax.set_xticks(range(len(A)), list(A))
ax.set_ylim(0.3, 1.07)
ax.set_ylabel("accuracy per dataset")
style(ax, "UCR accuracy over 92 datasets")
fig.text(0.01, 0.01, "box = middle 50% of datasets, thick line = median, whiskers = 5–95%, dots = datasets",
         fontsize=8, color="#5f5e58")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(run / "simple_box.png", dpi=180)
