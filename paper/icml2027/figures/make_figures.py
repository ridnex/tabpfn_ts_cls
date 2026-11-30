"""Figures for the paper, built from results/*.csv (5 Raindrop splits, mean)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "grid.color": "#e4e3df", "grid.linewidth": 0.5})
BLUE, ORANGE, AQUA, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b"

D = {ds: pd.read_csv(RES / f"raindrop_{ds.lower()}.csv") for ds in ("P12", "P19", "PAM")}
ST = pd.read_csv(RES / "stats_baseline.csv")


def mean(ds, tag, col, stats=False):
    d = ST[ST.dataset == ds] if stats else D[ds]
    s = d[d.method == tag].drop_duplicates("split", keep="last")
    assert len(s) >= 1, (ds, tag)
    return 100 * s[col].mean(), s.total_time.mean()


# ---------------------------------------------------------------- accuracy vs time
def fig_time():
    methods = [  # name, tag, stats-file, label offset (pts)
        ("Flat TabPFN-3", "flat_a100", False),
        ("Stats+XGBoost", "stats_xgb", True),
        ("Stats+TabPFN-3", "stats_tabpfn", True),
        ("catch22", "ts2_c22_a100", False),
        ("MultiRocket", "ts2_mr_full_a100", False),
        ("MASHT", "masht_a100", False),
        ("RocketPFN", "rocketpfn_masked_g1_gpu_a100", False),
        ("Ours 512-8-8", "interval_k512_m8e8_gpu_a100", False),
        ("Ours", "interval_k256_m8e1_gpu_a100", False),
    ]
    off = {"P12": {"Flat TabPFN-3": (5, -1), "Stats+XGBoost": (4, -8), "Stats+TabPFN-3": (5, -8),
                   "catch22": (4, -6), "MultiRocket": (-16, 5), "MASHT": (4, -6), "RocketPFN": (4, -2),
                   "Ours 512-8-8": (-14, 5), "Ours": (-16, 5)},
           "P19": {"Flat TabPFN-3": (4, -3), "Stats+XGBoost": (4, -3), "Stats+TabPFN-3": (4, -3),
                   "catch22": (4, -3), "MASHT": (4, -6), "RocketPFN": (4, -7),
                   "Ours 512-8-8": (-10, 5), "Ours": (-6, 5)}}
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    for ax, ds in zip(axes, ("P12", "P19")):
        for name, tag, st in methods:
            if ds == "P19" and name == "MultiRocket":
                continue
            y, t = mean(ds, tag, "auprc", st)
            ours = name == "Ours"
            ax.scatter(t, y, s=28 if ours else 14, color=BLUE if ours else GRAY, zorder=3 if ours else 5,
                       edgecolor="white", linewidth=0.8, marker="*" if ours else "o")
            if ours:
                ax.scatter(t, y, s=70, color=BLUE, marker="*", zorder=4, edgecolor="white", linewidth=0.8)
            ax.annotate(name, (t, y), xytext=off[ds].get(name, (4, -3)), textcoords="offset points",
                        fontsize=5.6, color=INK if ours else "#52514e", fontweight="bold" if ours else None)
        ax.set_xscale("log")
        ax.set_title(ds, pad=2)
        ax.grid(True, which="major", axis="y")
        ax.set_xlabel("time per split (s, A100)")
    axes[0].set_ylabel("AUPRC (%)")
    axes[0].set_xlim(2, 6000)
    axes[1].set_xlim(2, 600)
    axes[0].set_ylim(40, 62)
    axes[1].set_ylim(44.5, 61.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "time_vs_auprc.pdf")


# ---------------------------------------------------------------- sensor drop
def fig_drop():
    ratios = [0, 10, 20, 30, 40, 50]
    ours = "interval_k256_m8e1_gpu_v100_{}"
    rock = "rocketpfn_masked_g1_gpu_v100_{}"
    stat = "stats_tabpfn_v100_{}"
    panels = [("P12", "drop", "auprc", "P12, fixed (ranked)"), ("P12", "rdrop", "auprc", "P12, random"),
              ("P19", "rdrop", "auprc", "P19, random"), ("PAM", "drop", "f1", "PAM, fixed (ranked)"),
              ("PAM", "rdrop", "f1", "PAM, random")]
    # reported numbers (other protocols / splits, see paper)
    ref = {("P12", "rdrop"): [("DBGL", [52.1, 51.6, 48.4, 47.3, 42.7]), ("KEDGN", [43.6, 42.5, 40.0, 39.6, 39.2])],
           ("PAM", "drop"): [("ViTST", [93.7, 90.8, 87.6, 81.2, 80.8]), ("Raindrop", [75.2, 65.1, 48.4, 44.7, 38.0])]}
    fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.6))
    for ax, (ds, mode, col, title) in zip(axes, panels):
        tag = lambda f, r: f.format(f"{mode}{r}" if r else "drop0")
        series = [("Ours", BLUE, "o", [mean(ds, tag(ours, r), col)[0] for r in ratios]),
                  ("RocketPFN", ORANGE, "s", [mean(ds, tag(rock, r), col)[0] for r in ratios]),
                  ("Stats+TabPFN-3", AQUA, "^", [mean(ds, tag(stat, r), col, True)[0] for r in ratios])]
        for name, rv in ref.get((ds, mode), []):
            ax.plot(ratios[1:], rv, color=GRAY, lw=1.0, ls=(0, (3, 2)), marker="x", ms=3.5, zorder=1)
            ax.annotate(name, (50, rv[-1]), xytext=(2, 0), textcoords="offset points", fontsize=5.6,
                        color="#52514e", va="center")
        for name, c, mk, v in series:
            ax.plot(ratios, v, color=c, lw=1.4, marker=mk, ms=3.5, markeredgecolor="white",
                    markeredgewidth=0.6, label=name, zorder=3 if name == "Ours" else 2)
        ax.set_title(title, pad=2)
        ax.set_xticks(ratios)
        ax.set_xlim(-3, 62 if (ds, mode) in ref else 53)
        ax.grid(True, axis="y")
        ax.set_xlabel("sensors removed (%)")
        ax.set_ylabel("AUPRC (%)" if col == "auprc" else "macro F1 (%)", labelpad=1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04),
               handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "sensor_drop.pdf")


if __name__ == "__main__":
    fig_time()
    fig_drop()
    print("ok")
