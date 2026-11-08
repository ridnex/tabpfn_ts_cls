"""Stage-swap checkpoints from the v4 Phase 1 student (runs/distill_v4/best.ckpt) for the P19
plug-in tests (scripts/eval_raindrop.py --student), to find which stage loses accuracy:
  teacherS1_v4S23  teacher Stage 1 + v4 Stage 2 / linear Stage 3   (loss from S3 / S2)
  v4S12_teacherS3  v4 mlp Stage 1 + v4 Stage 2 + teacher full Stage 3  (loss from S1)
--s3-from <name>=<ckpt> ... (v5 Phase 3 init choice): teacher Stage 1 + 2 + the linear Stage 3 of
each student -> <out>/swap_teacherS12_<name>S3.ckpt (e.g. v2b=runs/distill_v2/v2b_step13024.ckpt)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tsfm.model.hybrid import DEFAULT_BASE_CKPT

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "runs/distill_v4/best.ckpt"))
    p.add_argument("--out", default=str(ROOT / "runs/distill_v4"))
    p.add_argument("--s3-from", nargs="*", default=[])
    args = p.parse_args()
    if args.s3_from:
        return s3_only(args)
    v4 = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = torch.load(DEFAULT_BASE_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    S1, S3 = "feature_distribution_embedder.", "icl_blocks."
    for k in base:  # v4 kept the teacher Stage 1 blocks frozen (Stage 1 target)
        if k.startswith(S1):
            assert torch.equal(base[k], v4["state_dict"][k]), k
    hyb = v4["tsfm_hybrid"]
    swaps = {
        "teacherS1_v4S23": ({"s3": hyb["s3"]}, lambda k: not k.startswith(S1 + "tsfm_mlp."), ()),
        "v4S12_teacherS3": ({"s1": hyb["s1"]}, lambda k: not k.startswith(S3), (S3,)),
    }
    for name, (cfg, keep_extra, from_teacher) in swaps.items():
        ck = dict(v4)
        ck["state_dict"] = {k: (base[k] if k.startswith(from_teacher) and k in base else v)
                            for k, v in v4["state_dict"].items()} if from_teacher else v4["state_dict"]
        ck["tsfm_extra"] = {k: v for k, v in v4["tsfm_extra"].items() if keep_extra(k)}
        ck["tsfm_hybrid"] = {**cfg, "note": f"stage swap {name} of {args.ckpt}"}
        out = Path(args.out) / f"swap_{name}.ckpt"
        torch.save(ck, out)
        print(f"[done] {out}  hybrid={list(cfg)}  extra={len(ck['tsfm_extra'])}", flush=True)


def s3_only(args) -> None:
    base = torch.load(DEFAULT_BASE_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    for spec in args.s3_from:
        name, path = spec.split("=", 1)
        src = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        s3 = src["tsfm_hybrid"]["s3"]
        ck = dict(src)  # Stage 3 (full layers frozen = teacher, linear layers trained) from src, rest teacher
        ck["state_dict"] = {k: (v if k.startswith("icl_blocks.") else base[k]) for k, v in src["state_dict"].items()}
        ck["tsfm_extra"] = {k: v for k, v in src["tsfm_extra"].items() if k.startswith("icl_blocks.")}
        ck["tsfm_hybrid"] = {"s3": s3, "note": f"teacher S1+S2 + linear S3 of {path}"}
        out = Path(args.out) / f"swap_teacherS12_{name}S3.ckpt"
        torch.save(ck, out)
        print(f"[done] {out}  s3={s3}  extra={len(ck['tsfm_extra'])}", flush=True)


if __name__ == "__main__":
    main()
