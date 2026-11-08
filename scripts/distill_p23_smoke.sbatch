#!/bin/bash
#SBATCH --job-name=dist-p23-smoke
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Phase 2 + Phase 3 smokes for one run (2 V100 as the full runs): Phase 2 smoke (init = Phase 1
# best.ckpt) 100 steps, stop, resume to 200, verify; then Phase 3 smoke (init = Phase 2 SMOKE
# best.ckpt + v2b linear Stage 3) the same -> runs/distill_<run>p{2,3}_smoke/PASSED
#   sbatch scripts/distill_p23_smoke.sbatch v5b
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DISTILL_WORKER_GPU=1 DISTILL_WORKERS=2
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  run: $1"
for P in 2 3; do
  N="distill_${1}p${P}_smoke"
  rm -rf "runs/$N"
  "$PY" -m tsfm.distill --config "configs/$N.yaml" --stop-at 100
  "$PY" -m tsfm.distill --config "configs/$N.yaml" --resume
  "$PY" scripts/distill_checks.py --train-verify --run "$N"
done
