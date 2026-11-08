#!/bin/bash
#SBATCH --job-name=dist6-smoke
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# v6 metadata A/B smoke (2 V100 as the full run, data workers on GPU 1): 100 steps, stop, resume to 200,
# verify (val CE falls, snapshots, checkpoint works in TabPFNClassifier on P12) -> runs/<name>/PASSED
#   sbatch scripts/distill_v6_smoke.sbatch configs/distill_v6a_smoke.yaml
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DISTILL_WORKER_GPU=1 DISTILL_WORKERS=2
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  PY: $PY  config: $1"
NAME=$(grep -m1 '^name:' "$1" | awk '{print $2}')
rm -rf "runs/$NAME"
"$PY" -m tsfm.distill --config "$1" --stop-at 100
"$PY" -m tsfm.distill --config "$1" --resume
"$PY" scripts/distill_checks.py --train-verify --run "$NAME"
