#!/bin/bash
#SBATCH --job-name=s1-plugin
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# P19 split 1 plug-in test of one fitted Stage 1 from the fit check (runs/s1_fit/mlps.pt):
# fitted Stage 1 + teacher Stage 2/3, interval K=512 x 8 members. Usage: sbatch s1_plugin.sbatch d3_AB_mix
set -uo pipefail
NAME=${1:?fit-check name, e.g. d3_AB_mix}
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
"$PY" scripts/s1_fit_export.py "$NAME" || exit 1
"$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split 1 --n-jobs "${SLURM_CPUS_PER_TASK:-6}" \
    --student "runs/s1_fit/$NAME.ckpt" --tag "s1fit_$NAME"
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
