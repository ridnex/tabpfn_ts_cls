#!/bin/bash
#SBATCH --job-name=realdag
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --array=0-14
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Real DAG test, Parts A + B (scripts/eval_realdag.py): R0, D1, D2, B1-B4 x TabPFN-3 / XGBoost, 8 members.
# Task = dataset x split (0-4 P12, 5-9 P19, 10-14 PAM). Own CSV per task; finished rows are skipped on restart.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); POOL=(1 1 1)   # R0 time averaging: none, the smoke job showed that full size fits (max 31.1 of 32 GB)
d=$((SLURM_ARRAY_TASK_ID / 5)); s=$((SLURM_ARRAY_TASK_ID % 5 + 1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$d]} split $s"
"$PY" scripts/eval_realdag.py --mode main --dataset ${DS[$d]} --split $s --r0-pool ${POOL[$d]}
rc=$?; echo "===== exit $rc ($(date -u +%T))"; exit $rc
