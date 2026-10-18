#!/bin/bash
#SBATCH --job-name=ncde
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Neural CDE protocol: ours (interval), RocketPFN no-norm, flat TabPFN on one dataset.
# Usage: sbatch --job-name=ncde-chartraj scripts/ncde.sbatch chartraj
#        sbatch --job-name=ncde-sepsis --time=05:00:00 scripts/ncde.sbatch sepsis
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
if [ "$1" = chartraj ]; then SETTINGS="--missing=0.3 --missing=0.5 --missing=0.7"; else SETTINGS="--oi --no-oi"; fi
for S in $SETTINGS; do
    F=$([ "$S" = --no-oi ] && echo "" || echo "$S")
    for M in "interval" "rocketpfn --rocket-no-norm" "flat"; do
        echo "===== $1 $S $M  ($(date -u +%F' '%H:%M:%S) UTC)"
        "$PY" scripts/eval_ncde.py --dataset "$1" $F --method $M --n-jobs 6
    done
done
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
