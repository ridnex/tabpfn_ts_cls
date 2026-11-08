"""Untrained attention-free Stage 1 student checkpoints (speed check only, random new weights).

    python scripts/make_s1mlp_ckpt.py --depths 0,1,3 --hidden 256
    -> runs/s1mlp_speed/d<depth>.ckpt  (use with profile_ops.py --student)

depth 0 = Stage 1 skipped (column stats still computed): the speed ceiling.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tabpfn.model_loading import load_model

from tsfm.model.hybrid import DEFAULT_BASE_CKPT, save_student, set_hybrid

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--depths", default="0,1,3")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--out", default=str(ROOT / "runs/s1mlp_speed"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in map(int, args.depths.split(",")):
        torch.manual_seed(0)
        model, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
        set_hybrid(model, {"s1": {"kind": "mlp", "depth": d, "hidden": args.hidden}})
        path = out / f"d{d}.ckpt"
        save_student(model, path, extra={"step": 0, "note": f"untrained mlp Stage 1, depth {d}"})
        n = sum(v.numel() for k, v in model.state_dict().items() if "tsfm_mlp" in k)
        print(f"{path}  new params {n}", flush=True)


if __name__ == "__main__":
    main()
