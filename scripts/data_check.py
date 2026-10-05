"""Is each synthetic family learnable, or mostly noise?

Per family, the same tasks go to:
  flat      - original TabPFN-3 on the raw series (no Stage 0)
  stage0_A  - Stage 0 512 after Phase A (backbone untouched = ~no finetuning)
  stage0_B  - Stage 0 512 after Phase B (our trained model)
  rocket    - MultiRocket + RidgeClassifierCV, a strong classic reference

rocket >> ours: learnable, room to learn.  Both low: mostly noise.

    python scripts/data_check.py --config configs/stage0_512_A.yaml --n 32
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tabpfn.architectures.interface import PerformanceOptions

from tsfm.data.common import DataConfig
from tsfm.data.sampler import TaskSampler
from tsfm.model.tspfn import load_finetuned, load_tspfn
from tsfm.train import task_loss

ROOT = Path(__file__).resolve().parents[1]


def rocket_acc(task) -> float:
    from aeon.transformations.collection.convolution_based import MultiRocket
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.preprocessing import StandardScaler

    xtr = task.x_train.float().cpu().numpy()[:, None, :].astype(np.float64)
    xte = task.x_test.float().cpu().numpy()[:, None, :].astype(np.float64)
    ytr, yte = task.y_train.cpu().numpy(), task.y_test.cpu().numpy()
    tf = MultiRocket(n_jobs=8, random_state=0)
    ztr, zte = tf.fit_transform(xtr), tf.transform(xte)
    sc = StandardScaler().fit(ztr)
    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(sc.transform(ztr), ytr)
    return float((clf.predict(sc.transform(zte)) == yte).mean())


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/stage0_512_A.yaml")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--sep", type=float, default=None, help="override data.sep_mult")
    p.add_argument("--noise", type=float, default=None, help="override data.noise_mult")
    p.add_argument("--out", default="results/data_check")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    data = dict(cfg["data"])
    if args.sep is not None:
        data["sep_mult"] = args.sep
    if args.noise is not None:
        data["noise_mult"] = args.noise
    print(f"[data] sep_mult={data.get('sep_mult', 1.0)} noise_mult={data.get('noise_mult', 1.0)}", flush=True)
    families = list(data.pop("generators"))

    models = {
        "flat": load_tspfn(None).cuda().eval(),
        "stage0_A": load_finetuned(ROOT / "runs/stage0_512_A/best.pt").cuda().eval(),
        "stage0_B": load_finetuned(ROOT / "runs/stage0_512_B/best.pt").cuda().eval(),
    }
    perf = PerformanceOptions(use_chunkwise_inference=True)
    cols = ["family", "task", "n_classes", "rows", "length"] + list(models) + ["rocket"]
    f = (out / "rows.csv").open("w", newline="")
    w = csv.DictWriter(f, cols)
    w.writeheader()
    summary = {}
    for fam in families:
        sampler = TaskSampler(DataConfig(generators={fam: 1.0}, **data), "cuda", seed=7)
        t0 = time.time()
        for i in range(args.n):
            task = sampler.sample()
            row = {"family": fam, "task": i, "n_classes": task.n_classes,
                   "rows": len(task.y_train) + len(task.y_test), "length": task.x_train.shape[1]}
            for m, model in models.items():
                row[m] = task_loss(model, task, perf)[1]
            row["rocket"] = rocket_acc(task)
            w.writerow(row)
            f.flush()
            summary.setdefault(fam, []).append(row)
        rs = summary[fam]
        print(f"{fam:10s} " + "  ".join(f"{k}={np.mean([r[k] for r in rs]):.3f}"
                                         for k in list(models) + ["rocket"])
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    f.close()

    keys = list(models) + ["rocket"]
    lines = [f"tasks per family = {args.n}", "",
             "| family | " + " | ".join(keys) + " | rocket − B | verdict |",
             "|---|" + "---|" * (len(keys) + 2)]
    for fam, rs in summary.items():
        mu = {k: float(np.mean([r[k] for r in rs])) for k in keys}
        gap = mu["rocket"] - mu["stage0_B"]
        verdict = ("learnable, room to learn" if mu["rocket"] >= 0.75 and gap >= 0.1
                   else "noisy (both low)" if mu["rocket"] < 0.7
                   else "ok / near ceiling")
        lines.append(f"| {fam} | " + " | ".join(f"{mu[k]:.3f}" for k in keys)
                     + f" | {gap:+.3f} | {verdict} |")
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
