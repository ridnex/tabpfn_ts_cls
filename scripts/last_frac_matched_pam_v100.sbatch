#!/bin/bash
#SBATCH --job-name=lastf-matched-pam-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Short-record test on PAM, MATCHED context: train AND test segments keep only their last f of the
# 600 steps (from their own last observation), earlier = NaN. f = 0 (full) / .5 / .25 / .1 / .05.
# 5 Raindrop splits, V100. Methods:
#   IV : ours 256-8-1, EXACTLY 1 estimator (TabPFN default 200-col cap, auto-scaling off), GPU features
#   RM : RocketPFN 1 group, NO filling (masked), no-norm, GPU
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for f in 0 0.5 0.25 0.1 0.05; do
    echo "===== split $s last frac $f matched ($(date -u +%T))"
    D="--dataset PAM --split $s --last-frac $f --matched"
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py $D --method interval --iv-gpu --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-no-autoscale --tag k256_m8e1_gpu_default_noas_v100_mlastf$f
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py $D --method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_mlastf$f
  done
done
echo "===== all done ($(date -u +%T))"
