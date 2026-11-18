#!/bin/bash
#SBATCH --job-name=stats-cmp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Stats baseline (arXiv 2602.19531) vs ours, P12 / P19 / PAM, 5 Raindrop splits, WITH static (default setting), one A100 node:
#   stats_xgb    : 4 stats per variable (CPU) + static columns + XGBoost 100 trees / depth 5 / lr 0.1 (CPU, 6 threads)
#   stats_tabpfn : same features (CPU) + TabPFN-3 defaults (GPU)
#   ours 256-8-1 : interval features on GPU + TabPFN-3, 8 members x 1 estimator
# -> results/stats_baseline.csv (stats) and results/raindrop_{p12,p19,pam}.csv (ours, tag *_statsjob)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
IV=(--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_a100_statsjob)
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for ds in P12 P19 PAM; do
    "$PY" scripts/eval_stats.py --dataset $ds --method stats_xgb --split $s
    "$PY" scripts/eval_stats.py --dataset $ds --method stats_tabpfn --split $s
  done
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${IV[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${IV[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM "${IV[@]}" --split $s
done
echo "===== all done ($(date -u +%T))"
