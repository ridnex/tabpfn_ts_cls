#!/bin/bash
#SBATCH --job-name=dist4p2-smoke
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Distillation v4 Phase 2 smoke (metadata; init = Phase 1 best.ckpt) on 2 V100 as the full run (data workers on GPU 1): 100 steps, stop,
# resume to 200, verify (loss falls, snapshots, checkpoint works in TabPFNClassifier on P12)
#   -> runs/distill_v4p2_smoke/PASSED
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DISTILL_WORKER_GPU=1 DISTILL_WORKERS=2
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  PY: $PY"
test -f runs/distill_v4/best.ckpt || { echo "no Phase 1 checkpoint"; exit 1; }
rm -rf runs/distill_v4p2_smoke
"$PY" -m tsfm.distill --config configs/distill_v4p2_smoke.yaml --stop-at 100
"$PY" -m tsfm.distill --config configs/distill_v4p2_smoke.yaml --resume
"$PY" scripts/distill_checks.py --train-verify --run distill_v4p2_smoke
