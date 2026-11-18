#!/bin/bash
#SBATCH --job-name=gstats-v100-all
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Option A, splits 1-4 (split 5 already done by gstats-v100, same tag -> 5 splits total),
# P12 / P19 / PAM, with static, V100. Same settings as scripts/gstats_v100.sbatch.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
A=(--method interval --iv-gpu --iv-global-stats --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1
   --tag k256_m8e1_gpu_gstats_default_v100)
for s in 1 2 3 4; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${A[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${A[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM "${A[@]}" --split $s
done
echo "===== all done ($(date -u +%T))"
