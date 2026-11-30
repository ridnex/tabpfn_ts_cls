"""Separate figures for the ours-vs-RocketPFN table analysis -> results/table_analysis/figs/.

    python scripts/table_analysis_figs.py
Reads results/table_analysis/{p12,p19}_s{1..5}.npz (scripts/table_analysis.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "results" / "table_analysis"
OUT = IN / "figs"
COL = {"ours": "#1f77b4", "rocket": "#d62728"}
NAME = {"ours": "Ours (256-8-1)", "rocket": "RocketPFN"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ("P12", "P19"):
        d = ds.lower()
        zs = [np.load(IN / f"{d}_s{k}.npz") for k in range(1, 6)]

        # 1) each column alone -> AUROC (5 splits pooled)
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in ("rocket", "ours"):
            a = np.concatenate([z[f"{m}__col_auc"] for z in zs])
            a = np.maximum(a, 1 - a)[np.isfinite(a)]
            ax.hist(a, bins=np.arange(0.5, 0.861, 0.01), weights=np.full(len(a), 100 / len(a)),
                    color=COL[m], alpha=0.5, label=NAME[m])
        ax.set(xlabel="AUROC of one column alone", ylabel="% of columns", title=f"{ds}: each column alone")
        ax.legend(frameon=False)
        save(fig, f"{d}_1_column_auroc.png")

        # 2) column x column |Spearman| (split 1, 300 random columns, clustered)
        for m in ("ours", "rocket"):
            R = zs[0][f"{m}__corr_sub"].astype(np.float64)
            keep = np.isnan(R).mean(1) < 0.5  # ours: drop columns that almost never share measured rows
            R = np.abs(np.nan_to_num(R[np.ix_(keep, keep)]))
            np.fill_diagonal(R, 1)
            o = leaves_list(linkage(squareform(1 - R, checks=False), "average"))
            fig, ax = plt.subplots(figsize=(5, 4.4))
            im = ax.imshow(R[np.ix_(o, o)], vmin=0, vmax=1, cmap="viridis")
            fig.colorbar(im, ax=ax, label="|Spearman r|", shrink=0.85)
            ax.set(title=f"{ds}: {NAME[m]}, column vs column", xticks=[], yticks=[])
            save(fig, f"{d}_2_corr_{m}.png")

        # 2b) variance explained by the first k shared directions (split 1 subset)
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in ("ours", "rocket"):
            R = zs[0][f"{m}__corr_sub"].astype(np.float64)
            keep = np.isnan(R).mean(1) < 0.5
            R = np.nan_to_num(R[np.ix_(keep, keep)])
            np.fill_diagonal(R, 1)
            ev = np.sort(np.clip(np.linalg.eigvalsh(R), 0, None))[::-1]
            c = np.cumsum(ev) / ev.sum() * 100
            ax.plot(np.arange(1, 61), c[:60], color=COL[m], lw=2, label=f"{NAME[m]} (1st: {c[0]:.1f}%)")
        ax.set(xlabel="number of directions k", ylabel="% of variation explained", ylim=(0, 100),
               title=f"{ds}: how much the columns share")
        ax.legend(frameon=False)
        save(fig, f"{d}_2_shared_directions.png")

        # 3a) attention on positive train patients, per test patient (last layer, 5 splits pooled)
        bins = np.linspace(-2.5, 4.5, 57)
        for m in ("ours", "rocket"):
            pos, neg = [], []
            for z in zs:
                v = np.log2(z[f"{m}__pos_mass"][-1] / (z["ytr"] == 1).mean())
                pos.append(v[z["yt"] == 1])
                neg.append(v[z["yt"] == 0])
            pos, neg = np.concatenate(pos), np.concatenate(neg)
            auc = np.mean([float(np.mean(z[f"{m}__layer_auc"][-1])) for z in zs])
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(neg, bins, weights=np.full(len(neg), 100 / len(neg)), color="gray", alpha=0.5, label="negative test patients")
            ax.hist(pos, bins, weights=np.full(len(pos), 100 / len(pos)), color=COL[m], alpha=0.55, label="positive test patients")
            ax.axvline(0, color="k", ls="--", lw=1)
            ax.set_xticks([-2, -1, 0, 1, 2, 3, 4], ["÷4", "÷2", "×1", "×2", "×4", "×8", "×16"])
            ax.set(xlabel="attention on positive train patients vs uniform", ylabel="% of test patients",
                   title=f"{ds}: {NAME[m]}, attention (AUROC {auc:.3f})")
            ax.legend(frameon=False, loc="upper left")
            save(fig, f"{d}_3_attention_{m}.png")

        # 3b) attention map (split 1): 200 test patients x train patients sorted by label, binned
        z = zs[0]
        ytr, yt, sel = z["ytr"], z["yt"], z["sel"]
        order, rows = np.argsort(ytr, kind="stable"), np.argsort(yt[sel], kind="stable")
        nneg = int((ytr == 0).sum())
        eb = np.concatenate([np.linspace(0, nneg, 91)[:-1], np.linspace(nneg, len(ytr), 31)]).astype(int)
        for m in ("ours", "rocket"):
            W = z[f"{m}__w_last"].astype(np.float32)[rows][:, order] * len(ytr)
            Wb = np.stack([W[:, a:b].mean(1) for a, b in zip(eb[:-1], eb[1:])], 1)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(np.log2(np.clip(Wb, 1 / 8, 8)), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
            ax.axvline(89.5, color="k", lw=1)
            ax.axhline(99.5, color="k", lw=1)
            ax.set_xticks([45, 105], ["negative", "positive"])
            ax.set_yticks([50, 150], ["negative", "positive"])
            ax.set(xlabel="train patients (sorted by label)", ylabel="test patients",
                   title=f"{ds}: {NAME[m]}, last-layer attention")
            cb = fig.colorbar(im, ax=ax, shrink=0.85)
            cb.set_ticks([-3, -2, -1, 0, 1, 2, 3], labels=["÷8", "÷4", "÷2", "×1", "×2", "×4", "×8"])
            cb.set_label("attention vs uniform")
            save(fig, f"{d}_3_attention_map_{m}.png")

        # 3c) attention alone -> AUROC per layer (5-split mean)
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in ("ours", "rocket"):
            ax.plot(np.mean([z[f"{m}__layer_auc"] for z in zs], 0), "o-", ms=3, color=COL[m], label=NAME[m])
        ax.set(xlabel="attention layer", ylabel="AUROC of attention", title=f"{ds}: attention alone, per layer")
        ax.legend(frameon=False)
        save(fig, f"{d}_3_attention_layers.png")


if __name__ == "__main__":
    main()
