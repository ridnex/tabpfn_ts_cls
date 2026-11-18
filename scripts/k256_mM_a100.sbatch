#!/bin/bash
#SBATCH --job-name=k256-mM-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Ours K=256 x M members (M from env, 8|16|32|64) x EXACTLY 1 estimator: TabPFN default (200-col cap), auto-scaling OFF
# GPU features, with static, P12 / P19, 5 Raindrop splits, one A100 node.
# sbatch --export=ALL,M=16 scripts/k256_mM_a100.sbatch   Tags: k256_m${M}e1_gpu_default_noas_a100 -> results/raindrop_{p12,p19}.csv
set -uo pipefail
: "${M:?set M=16|32|64}"
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  M=$M"
A="--method interval --iv-gpu --iv-tabpfn-default"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for DS in P12 P19; do
    if [ "$DS" = P12 ]; then E=(scripts/eval_raindrop_p12.py); else E=(scripts/eval_raindrop.py --dataset P19); fi
    PYTHONPATH=src "$PY" "${E[@]}" --split $s $A --iv-k 256 --iv-members $M --iv-estimators 1 --iv-no-autoscale --tag k256_m${M}e1_gpu_default_noas_a100
  done
done
echo "===== all done ($(date -u +%T))"
