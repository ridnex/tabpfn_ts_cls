#!/bin/bash
#SBATCH --job-name=gstats-a100-all
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Option A on A100, 5 splits, P12 / P19 / PAM, with static; same job = fair timing:
#   OA  : ours 256-8-1 GPU interval features + 4 global stats/var (GPU), TabPFN pure default
#   OLD : ours 256-8-1 GPU interval features, old setting (all_features)
#   ST  : stats + TabPFN baseline (paper replication)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
OA=(--method interval --iv-gpu --iv-global-stats --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1
    --tag k256_m8e1_gpu_gstats_default_a100)
OLD=(--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_a100_gstatsjob)
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for M in OA OLD; do
    declare -n X=$M
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${X[@]}" --split $s
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${X[@]}" --split $s
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM "${X[@]}" --split $s
  done
  for ds in P12 P19 PAM; do
    "$PY" scripts/eval_stats.py --dataset $ds --method stats_tabpfn --split $s --tag a100_gstatsjob
  done
done
echo "===== all done ($(date -u +%T))"
