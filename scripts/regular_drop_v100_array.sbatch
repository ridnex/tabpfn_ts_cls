#!/bin/bash
#SBATCH --job-name=regular-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Regular datasets with discarded data (scripts/eval_regular_drop.py): ours 256-8-1 vs RocketPFN masked g1, NaN kept.
#   A: 10 UEA, test channels dropped, ratio 0 (shared with B) + 10..50% x seeds 1-5
#   B: 10 UEA, time steps dropped (train + test, all channels), 30/50/70% x seeds 1-5
#   C: 92 UCR, time steps dropped (train + test), 0 + 30/50/70% x seeds 1-5
# Task 0 = UEA (A + B, both methods), task 1 = UCR ours, task 2 = UCR RocketPFN. Resumes per row.
# -> results/regular_drop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
OURS="--method interval --tag k256_m8e1_gpu --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1"
ROCK="--method rocketpfn --tag masked_g1 --rocket-no-norm --rocket-masked --groups 1"
R="$PY scripts/eval_regular_drop.py"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  task $SLURM_ARRAY_TASK_ID"
run() { echo "===== $* ($(date -u +%T))"; $R "$@" || exit 1; }
case $SLURM_ARRAY_TASK_ID in
  0) for M in "$OURS" "$ROCK"; do
       run --suite uea --exp A --ratio 0 --seed 1 $M
       for s in 1 2 3 4 5; do
         for r in 0.1 0.2 0.3 0.4 0.5; do run --suite uea --exp A --ratio $r --seed $s $M; done
         for r in 0.3 0.5 0.7; do run --suite uea --exp B --ratio $r --seed $s $M; done
       done
     done ;;
  1|2) M="$OURS"; [ "$SLURM_ARRAY_TASK_ID" = 2 ] && M="$ROCK"
     run --suite ucr --exp B --ratio 0 --seed 1 $M
     for s in 1 2 3 4 5; do for r in 0.3 0.5 0.7; do run --suite ucr --exp B --ratio $r --seed $s $M; done; done ;;
esac
echo "===== all done ($(date -u +%T))"
