#!/bin/bash
#SBATCH --job-name=regular-drop-d-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# D: 92 UCR, time steps dropped in TEST only (train complete), 30/50/70% x seeds 1-5 (0% = C's 0% row).
# Test masks identical to C (B). Task 0 = ours 256-8-1, task 1 = RocketPFN masked g1. Resumes per row.
# -> results/regular_drop.csv (exp D)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
OURS="--method interval --tag k256_m8e1_gpu --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1"
ROCK="--method rocketpfn --tag masked_g1 --rocket-no-norm --rocket-masked --groups 1"
M="$OURS"; [ "$SLURM_ARRAY_TASK_ID" = 1 ] && M="$ROCK"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  task $SLURM_ARRAY_TASK_ID"
for s in 1 2 3 4 5; do for r in 0.3 0.5 0.7; do
  echo "===== ucr D ratio $r seed $s ($(date -u +%T))"
  "$PY" scripts/eval_regular_drop.py --suite ucr --exp D --ratio $r --seed $s $M || exit 1
done; done
echo "===== all done ($(date -u +%T))"
