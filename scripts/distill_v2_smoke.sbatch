#!/bin/bash
#SBATCH --job-name=dist2-smoke
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Distillation v2 smoke (job A): hybrid exactness + zero-shot checks, zero-shot stage timing
# (teacher vs untrained student, P19), then 100 steps, stop, resume to 200, verify
#   -> runs/distill_${V}_smoke/HYBRID_OK, PASSED   (V=v2 default; V=v3 for configs/distill_v3_smoke.yaml)
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
V=${V:-v2}
rm -rf "runs/distill_${V}_smoke"
"$PY" scripts/distill_checks.py --hybrid-check --config "configs/distill_${V}_smoke.yaml"
if [ "$V" = v2 ]; then "$PY" scripts/profile_stages.py --exps rows --rows 10000,all; fi  # teacher (once)
"$PY" scripts/profile_stages.py --exps rows --rows 10000,all --student "runs/distill_${V}_smoke/zeroshot.ckpt"
"$PY" -m tsfm.distill --config "configs/distill_${V}_smoke.yaml" --stop-at 100
"$PY" -m tsfm.distill --config "configs/distill_${V}_smoke.yaml" --resume
"$PY" scripts/distill_checks.py --train-verify --run "distill_${V}_smoke"
