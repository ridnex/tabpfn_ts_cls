#!/bin/bash
#SBATCH --job-name=last-hours-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# New-patient test (option 1): TEST patients keep only their last w hours (own clock), earlier = NaN;
# train untouched. w = 0 (full record, baseline in the same job) / 24 / 12 / 6 / 3 / 1 h.
# P12 + P19, 5 Raindrop splits, V100, static included. Methods:
#   IV : ours fast 256-8-1, GPU features, TabPFN pure default
#   RM : RocketPFN 1 group, NO filling (masked), no-norm, GPU
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for h in 0 24 12 6 3 1; do
    echo "===== split $s last $h h ($(date -u +%T))"
    D="--split $s --last-hours $h"
    for M in \
      "--method interval --iv-gpu --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_default_v100_last$h" \
      "--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_last$h"; do
      PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $M $D
      PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $M $D
    done
  done
done
echo "===== all done ($(date -u +%T))"
