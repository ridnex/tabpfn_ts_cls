#!/bin/bash
#SBATCH --job-name=nonhealth
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Non-health datasets: ours 256-8-1 (GPU feats) vs RocketPFN 1 group no filling, 5 splits, both on ONE A100.
#   sbatch --export=ALL,DS=W3 scripts/nonhealth_a100.sbatch      (3W oil wells, scripts/prep_w3.py)
#   sbatch --export=ALL,DS=TS2C scripts/nonhealth_a100.sbatch    (TimeSen2Crop, scripts/prep_ts2c.py)
# -> results/raindrop_{w3,ts2c}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
E=(scripts/eval_raindrop.py --dataset "$DS")
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ds: $DS  host: $(hostname)"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  "$PY" "${E[@]}" --split $s --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_a100
  "$PY" "${E[@]}" --split $s --method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_a100
done
echo "===== all done ($(date -u +%T))"
