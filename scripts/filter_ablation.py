"""Which Stage 0 filters help: random or trainable? Which stats?

1. Drift: how far the trainable filters moved from their random init.
2. Knockouts on UCR (1 estimator): drop a bank or a stat's columns, or reset
   the trainable filters to their init, and compare with the full model.

    python scripts/filter_ablation.py --ckpt runs/stage0_512_B/best.pt --resamples 0-4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tsfm.model.stage0 import N_STATS, Stage0
from tsfm.model.tspfn import TSPFNClassifier, load_finetuned

ROOT = Path(__file__).resolve().parents[1]
TABPFN_REPO = Path("/ibex/user/zharkyy/TabPFN")
STATS = ["PPV", "MPV", "MIPV", "LSPV"]


def drift(s0: Stage0, init: Stage0) -> dict:
    out = {}
    for n in ("w_trainable", "b_trainable"):
        a, b = getattr(s0, n).detach().cpu(), getattr(init, n).detach()
        out[n] = float((a - b).norm() / b.norm())
    # Sanity: the frozen bank must be exactly its init.
    out["w_random_changed"] = bool(not torch.equal(s0.w_random.cpu(), init.w_random))
    return out


def variants(s0: Stage0) -> dict[str, np.ndarray | None]:
    n_rand_cols = s0.n_random * N_STATS
    cols = np.arange(s0.n_columns)
    stat = cols % N_STATS
    v = {"full": None, "trainable_reset": None,
         "random_only": cols[:n_rand_cols], "trainable_only": cols[n_rand_cols:]}
    for i, name in enumerate(STATS):
        v[f"no_{name}"] = cols[stat != i]
        v[f"only_{name}"] = cols[stat == i]
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/stage0_512_B/best.pt")
    p.add_argument("--resamples", default="0-4")
    p.add_argument("--out", default="results/filter_ablation")
    args = p.parse_args()
    from aeon.benchmarking.resampling import stratified_resample_data
    from aeon.datasets import load_classification

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    model = load_finetuned(ROOT / args.ckpt)
    s0 = model.stage0
    init = Stage0(**model.stage0_cfg)
    d = drift(s0, init)
    print(f"[drift] {d}", flush=True)
    (out / "drift.json").write_text(json.dumps(d, indent=2))

    clf = TSPFNClassifier(model, n_estimators=1)
    trained = {n: getattr(s0, n).detach().clone() for n in ("w_trainable", "b_trainable")}
    keep: dict = {"cols": None}
    s0.register_forward_hook(lambda m, i, o: o if keep["cols"] is None else o[..., keep["cols"]])

    a, b = args.resamples.split("-")
    resamples = range(int(a), int(b) + 1)
    names = [e["name"] for e in json.loads((TABPFN_REPO / "configs/ucr92.json").read_text())["datasets"]]
    rows_path = out / "rows.csv"
    f = rows_path.open("w", newline="")
    w = csv.DictWriter(f, ["dataset", "resample", "variant", "n_cols", "accuracy"])
    w.writeheader()
    vs = variants(s0)
    for r in resamples:
        for name in names:
            try:
                Xtr, ytr = load_classification(name, split="train", extract_path=str(TABPFN_REPO / "data/ucr"))
                Xte, yte = load_classification(name, split="test", extract_path=str(TABPFN_REPO / "data/ucr"))
                if r > 0:
                    Xtr, ytr, Xte, yte = stratified_resample_data(Xtr, ytr, Xte, yte, random_state=r)
                Xtr, Xte = np.asarray(Xtr)[:, 0, :], np.asarray(Xte)[:, 0, :]
                clf.fit(Xtr, ytr)
                for v, cols in vs.items():
                    with torch.no_grad():
                        src = init if v == "trainable_reset" else None
                        for n in trained:
                            getattr(s0, n).copy_(getattr(src, n) if src else trained[n])
                    keep["cols"] = None if cols is None else torch.as_tensor(cols, device="cuda")
                    acc = float((clf.predict(Xte) == yte).mean())
                    w.writerow({"dataset": name, "resample": r, "variant": v,
                                "n_cols": s0.n_columns if cols is None else len(cols), "accuracy": acc})
                f.flush()
                print(f"  r{r} {name}", flush=True)
            except Exception as exc:  # e.g. OOM on the largest datasets
                print(f"  r{r} {name} FAILED: {type(exc).__name__}: {exc}", flush=True)
                torch.cuda.empty_cache()
    f.close()
    keep["cols"] = None

    # Summary: mean over datasets of mean over resamples, on datasets complete in every variant.
    acc: dict = {}
    for row in csv.DictReader(rows_path.open()):
        acc.setdefault(row["variant"], {}).setdefault(row["dataset"], []).append(float(row["accuracy"]))
    common = set.intersection(*(set(x) for x in acc.values()))
    mean = {v: float(np.mean([np.mean(acc[v][ds]) for ds in common])) for v in acc}
    lines = [f"datasets={len(common)} resamples={list(resamples)}", f"drift: {d}", "",
             "| variant | acc | Δ vs full |", "|---|---|---|"]
    lines += [f"| {v} | {m:.4f} | {m - mean['full']:+.4f} |" for v, m in mean.items()]
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
