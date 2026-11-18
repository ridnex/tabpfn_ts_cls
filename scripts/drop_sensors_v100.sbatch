#!/bin/bash
#SBATCH --job-name=drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=05:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Raindrop "leave FIXED sensors out" (IG density ranking, val/test only, removed sensors = NaN),
# ratios 0 (reference) / 10..50 %, P12 / P19 / PAM, 5 Raindrop splits, with static, one V100 node:
#   ours 256-8-1 (GPU interval features) | RocketPFN 1 group, gap filling (GPU) | RocketPFN 1 group, no filling (GPU masked)
# -> results/raindrop_{p12,p19,pam}.csv, tags *_v100_drop<r> (accuracy + total time)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for r in 0 10 20 30 40 50; do
    echo "===== split $s drop $r% ($(date -u +%T))"
    D=(--split $s --drop-ratio $(awk "BEGIN{print $r/100}"))
    for A in "--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100_drop$r" \
             "--method rocketpfn --rocket-no-norm --rocket-gpu --groups 1 --tag nonorm_g1_gpu_v100_drop$r" \
             "--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_drop$r"; do
      PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $A "${D[@]}"
      PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $A "${D[@]}"
      PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $A "${D[@]}"
    done
  done
done
echo "===== all done ($(date -u +%T))"
