#!/bin/bash
#SBATCH --job-name=ctx-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Idea 3 (row-side randomness): each member hides its own random share p of the TRAIN (context)
# observations before answering the questions; test untouched. Same questions as baseline (paired).
# Ours 256-8-1, GPU features, TabPFN pure default, static, P12 / P19 / PAM, 5 Raindrop splits, one V100.
# Tags k256_m8e1_gpu_default_v100_cd<p>, p = 0 (baseline, same node) / 0.1 / 0.3
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
BASE="--method interval --iv-gpu --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1"
T=k256_m8e1_gpu_default_v100_cd
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for p in 0 0.1 0.3; do
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $BASE --iv-ctx-drop $p --split $s --tag $T$p
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $BASE --iv-ctx-drop $p --split $s --tag $T$p
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $BASE --iv-ctx-drop $p --split $s --tag $T$p
  done
done
echo "===== all done ($(date -u +%T))"
