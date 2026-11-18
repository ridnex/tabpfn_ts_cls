#!/bin/bash
#SBATCH --job-name=rocket-masked-g10
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# RocketPFN, 10 groups (paper default), NO gap filling: GPU masked Rocket on real observations
# only (NaN kept), no-norm, with static, A100, 5 splits, P12 / P19 / PAM / PN12.
# tag rocketpfn_masked_g10_gpu_a100 -> results/raindrop_*.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
R=(--method rocketpfn --rocket-no-norm --rocket-masked --groups 10 --tag masked_g10_gpu_a100)
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${R[@]}" --split $s
  for ds in P19 PAM PN12; do
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset $ds "${R[@]}" --split $s
  done
done
echo "===== all done ($(date -u +%T))"
