#!/bin/bash
#SBATCH --job-name=v1-ksweep-m1-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Ours K-1-1 with TabPFN v1 (2022, DAG prior) instead of TabPFN-3: GPU interval features, 1 member,
# 1 v1 ensemble config. v1 takes <= 100 cols -> questions split into equal chunks (+ static in each),
# chunks averaged. Array task = K in {32, 64, 100, 128, 256, 512}; P12 / P19 / PAM, 5 Raindrop splits, static on.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
KS=(32 64 100 128 256 512); K=${KS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  K=$K"
M="--method interval --iv-v1 --iv-gpu --iv-k $K --iv-members 1 --iv-estimators 1 --tag v1_k${K}_m1e1_gpu_v100"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $M --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $M --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $M --split $s
done
echo "===== all done ($(date -u +%T))"
