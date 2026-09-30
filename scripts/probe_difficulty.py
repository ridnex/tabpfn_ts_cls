"""How hard is each synthetic family? Target: 0.6-0.9 accuracy, not ~1.0.

Scores each family with two models:
  stage0_init - original TabPFN-3 + Stage 0 at init (random filters, no training)
  w32         - our best earlier model (runs/phaseB/best.pt, raw series input)
and saves example plots per family.

    python scripts/probe_difficulty.py --config configs/stage0_512_A.yaml --n 48
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from tabpfn.architectures.interface import PerformanceOptions  # noqa: E402

from tsfm.data.common import DataConfig  # noqa: E402
from tsfm.data.sampler import TaskSampler  # noqa: E402
from tsfm.model.tspfn import load_finetuned, load_tspfn  # noqa: E402
from tsfm.train import task_loss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "probe"


def plot(name, tasks):
    fig, axes = plt.subplots(len(tasks), 3, figsize=(12, 2 * len(tasks)), squeeze=False)
    for i, t in enumerate(tasks):
        for c in range(min(3, t.n_classes)):
            for j in (t.y_train == c).nonzero().squeeze(1)[:3].tolist():
                axes[i, c].plot(t.x_train[j].cpu(), lw=0.8)
            axes[i, c].set_title(f"{t.generator}  K={t.n_classes} L={t.x_train.shape[1]}  class {c}",
                                 fontsize=7)
            axes[i, c].tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=100)
    plt.close(fig)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--n", type=int, default=48)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = dict(cfg["data"])
    families = list(data.pop("generators"))

    models = {
        "stage0_init": load_tspfn(None, stage0=cfg["stage0"]).cuda().eval(),
        "w32": load_finetuned(ROOT / "runs/phaseB/best.pt").cuda().eval(),
    }
    perf = PerformanceOptions(use_chunkwise_inference=True)
    print(f"{'family':12s} " + "  ".join(f"{m:>11s}" for m in models), flush=True)
    for fam in families:
        sampler = TaskSampler(DataConfig(generators={fam: 1.0}, **data), "cuda", seed=7)
        tasks = [sampler.sample() for _ in range(args.n)]
        accs = {m: np.mean([task_loss(model, t, perf)[1] for t in tasks]) for m, model in models.items()}
        print(f"{fam:12s} " + "  ".join(f"{accs[m]:11.3f}" for m in models), flush=True)
        plot(fam, tasks[:4])
    print(f"[ok] plots in {OUT}", flush=True)


if __name__ == "__main__":
    main()
