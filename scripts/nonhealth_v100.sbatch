#!/bin/bash
#SBATCH --job-name=nonhealth-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Non-health datasets: ours 256-8-1 (GPU feats) vs RocketPFN 1 group no filling, 5 splits, both on the SAME V100 within a split.
#   sbatch --time=01:00:00 --export=ALL,DS=W3 scripts/nonhealth_v100.sbatch      (3W oil wells, scripts/prep_w3.py)
#   sbatch --array=1-5 --export=ALL,DS=TS2C scripts/nonhealth_v100.sbatch (task = split)    (TimeSen2Crop, scripts/prep_ts2c.py)
# -> results/raindrop_{w3,ts2c}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
E=(scripts/eval_raindrop.py --dataset "$DS")
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ds: $DS  host: $(hostname)"
for s in ${SLURM_ARRAY_TASK_ID:-1 2 3 4 5}; do
  echo "===== split $s ($(date -u +%T))"
  "$PY" "${E[@]}" --split $s --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100
  "$PY" "${E[@]}" --split $s --method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100
done
echo "===== all done ($(date -u +%T))"
