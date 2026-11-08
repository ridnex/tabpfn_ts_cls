#!/bin/bash
#SBATCH --job-name=s1-fit
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Fit check of the attention-free Stage 1 (scripts/s1_fit_check.py): synthetic cache -> fit
# depth x summary x data grid -> runs/s1_fit/results.csv + best.ckpt; then the plug-in test:
# best fitted Stage 1 + teacher Stage 2/3 on P19 split 1 (interval K=512 x 8 members).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
"$PY" scripts/s1_fit_check.py --out runs/s1_fit --workers 2 || exit 1
echo "===== plug-in P19 split 1 ($(date -u +%F' '%H:%M:%S) UTC)"
"$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split 1 --n-jobs "${SLURM_CPUS_PER_TASK:-6}" \
    --student runs/s1_fit/best.ckpt --tag s1fit_best
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
