#!/bin/bash
#SBATCH --job-name=stats-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Stats baseline (arXiv 2602.19531) on a V100 node, P12 / P19 / PAM, 5 Raindrop splits, WITH static:
#   stats_xgb    : 4 stats per variable (CPU) + static + XGBoost 100 trees / depth 5 / lr 0.1 (CPU, 6 threads)
#   stats_tabpfn : same features (CPU) + TabPFN-3 defaults (GPU)
# Same as the stats part of stats_compare.sbatch (A100); tag v100 -> results/stats_baseline.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for ds in P12 P19 PAM; do
    "$PY" scripts/eval_stats.py --dataset $ds --method stats_xgb --split $s --tag v100
    "$PY" scripts/eval_stats.py --dataset $ds --method stats_tabpfn --split $s --tag v100
  done
done
echo "===== all done ($(date -u +%T))"
