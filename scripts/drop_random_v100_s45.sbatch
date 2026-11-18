#!/bin/bash
#SBATCH --job-name=drop-random-v100-s45
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Splits 4-5 only (main job 55479757 stopped after split 3). Sensor-drop, KEDGN / DBGL protocol: uniformly RANDOM fixed set of sensors (seed = split, nested over
# ratios), hidden (NaN) on test, train untouched. P12 / P19 / PAM, 5 splits, ratios 10-50%, V100.
# (ratio 0 = the earlier *_drop0 / gstats runs.) Methods:
#   IV : ours 256-8-1 GPU features (old setting, all_features; same as drop_sensors_v100)
#   OA : Option A = ours 256-8-1 + 4 global stats, TabPFN pure default
#   RF : RocketPFN 1 group, gaps filled, no-norm, GPU
#   RM : RocketPFN 1 group, NO filling (masked), no-norm, GPU
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 4 5; do
  for r in 10 20 30 40 50; do
    echo "===== split $s ratio $r% ($(date -u +%T))"
    D="--split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}")"
    for M in \
      "--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100_rdrop$r" \
      "--method interval --iv-gpu --iv-global-stats --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_gstats_default_v100_rdrop$r" \
      "--method rocketpfn --rocket-no-norm --rocket-gpu --groups 1 --tag nonorm_g1_gpu_v100_rdrop$r" \
      "--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_rdrop$r"; do
      PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $M $D
      PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $M $D
      PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $M $D
    done
  done
done
echo "===== all done ($(date -u +%T))"
