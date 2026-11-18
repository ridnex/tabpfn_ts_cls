#!/bin/bash
#SBATCH --job-name=ucr-iv256
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Ours 256-8-1 (GPU interval features, TabPFN pure default) on UCR 92 x 30 resamples, V100.
# 5 array tasks; task t runs resamples t, t+5, ..., t+25 (6 each). Resumes per dataset.
# -> results/ucr_interval_k256_m8e1_gpu_v100/resample_RR.csv; rank vs HC2 / InceptionTime / ROCKET /
#    DrCIF / TS-CHIEF (published) + our RocketPFN afterwards.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
OUTD=results/ucr_interval_k256_m8e1_gpu_v100
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  task ${SLURM_ARRAY_TASK_ID}"
for k in 0 1 2 3 4 5; do
  R=$((SLURM_ARRAY_TASK_ID + 5 * k))
  echo "===== resample $R ($(date -u +%T))"
  "$PY" scripts/eval_ucr_interval.py --resample "$R" --out "$OUTD/resample_$(printf %02d "$R").csv" \
    --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-tabpfn-default
done
echo "===== done ($(date -u +%T))"
