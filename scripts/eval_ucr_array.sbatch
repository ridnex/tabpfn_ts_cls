#!/bin/bash
#SBATCH --job-name=tsfm-ucr30
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out

# One array task per resample. Usage:
#   sbatch --array=1-29%6 scripts/eval_ucr_array.sbatch [CKPT] [TAG]
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
CKPT="${1:-runs/phaseB/best.pt}"; TAG="${2:-phaseB}"
R="${SLURM_ARRAY_TASK_ID}"
OUT="$PROJ/results/ucr_${TAG}_30/resample_$(printf %02d "$R").csv"
echo "=== node: $(hostname)  resample $R  ckpt: $CKPT"
"$PY" scripts/eval_ucr.py --ckpt "$CKPT" --tag "$TAG" --resample "$R" --out "$OUT"
