#!/bin/bash
#SBATCH --job-name=gstats-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Option A test, Raindrop split 5, P12 / P19 / PAM, with static, A100:
#   ours 256-8-1 (GPU interval features) + 4 whole-series stats per variable (GPU), TabPFN fully default
#   (no all_features: 200-col cap, n_estimators=1 auto-raised to cover all columns)
# -> results/raindrop_{p12,p19,pam}.csv, tag interval_k256_m8e1_gpu_gstats_default_a100
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
A=(--method interval --iv-gpu --iv-global-stats --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1
   --tag k256_m8e1_gpu_gstats_default_a100 --split 5)
PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${A[@]}"
PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${A[@]}"
PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM "${A[@]}"
echo "===== all done ($(date -u +%T))"
