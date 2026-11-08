"""Export one fitted Stage 1 from the fit check (<fit>/mlps.pt, e.g. d3_AB_mix) as a student
checkpoint (teacher + that Stage 1) for the P19 plug-in test (scripts/eval_raindrop.py --student)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tabpfn.model_loading import load_model

from tsfm.model.hybrid import DEFAULT_BASE_CKPT, save_student, set_hybrid

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")  # d{depth}_{summary}_{data}
    p.add_argument("--fit", default=str(ROOT / "runs/s1_fit"))
    p.add_argument("--hidden", type=int, default=256)  # as in s1_fit_check.py
    args = p.parse_args()
    depth, summary, _ = args.name.split("_")
    sd = torch.load(Path(args.fit) / "mlps.pt")[args.name]
    student, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
    set_hybrid(student, {"s1": {"kind": "mlp", "depth": int(depth[1:]), "hidden": args.hidden,
                                "summary": summary}})
    student.feature_distribution_embedder.tsfm_mlp.load_state_dict(sd)
    out = Path(args.fit) / f"{args.name}.ckpt"
    save_student(student, out, extra={"note": f"s1 fit check {args.name}"})
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
