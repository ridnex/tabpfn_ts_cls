#!/bin/bash
#SBATCH --job-name=parallel-ucr
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
TAG="$1"
OUT="results/parallel_${TAG}/resample_${SLURM_ARRAY_TASK_ID}.csv"
if [ "$TAG" = baseline ]; then
    "$PY" scripts/eval_ucr.py --baseline --tag parallel_baseline --resample "$SLURM_ARRAY_TASK_ID" --out "$OUT"
else
    "$PY" scripts/eval_ucr.py --ckpt "runs/parallel_${TAG}/best.pt" --tag "parallel_${TAG}" --resample "$SLURM_ARRAY_TASK_ID" --out "$OUT"
fi
