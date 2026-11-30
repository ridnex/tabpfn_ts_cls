#!/bin/bash
#SBATCH --job-name=ucr-iv512pool
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Ours 512-8-8 + pool stats (base 7 + MultiRocket ppv/mpv/mipv/lspv on value > tau; GPU interval features, TabPFN pure default: 8 estimators, 200-col cap) on UCR 92 x 30 resamples, V100.
# 6 array tasks (6 V100 in parallel); task t runs resamples t, t+6, ..., t+24 (5 each). Resumes per dataset.
# -> results/ucr_interval_k512_m8e8_pool_gpu_v100/resample_RR.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
OUTD=results/ucr_interval_k512_m8e8_pool_gpu_v100
mkdir -p "$OUTD"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  task ${SLURM_ARRAY_TASK_ID}"
for k in 0 1 2 3 4; do
  R=$((SLURM_ARRAY_TASK_ID + 6 * k))
  echo "===== resample $R ($(date -u +%T))"
  "$PY" scripts/eval_ucr_interval.py --resample "$R" --out "$OUTD/resample_$(printf %02d "$R").csv" \
    --iv-gpu --iv-k 512 --iv-members 8 --iv-estimators 8 --iv-tabpfn-default --iv-stats pool
done
echo "===== done ($(date -u +%T))"
