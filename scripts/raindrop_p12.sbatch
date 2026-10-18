#!/bin/bash
#SBATCH --job-name=rd-p12
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# P12 Raindrop protocol, one method over the 5 official splits.
# Usage: sbatch --job-name=rd-p12-interval scripts/raindrop_p12.sbatch interval "--iv-k 1024"
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
for S in 1 2 3 4 5; do
    echo "===== split $S  ($(date -u +%F' '%H:%M:%S) UTC)"
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py --method "$1" --split "$S" --n-jobs "${SLURM_CPUS_PER_TASK:-6}" ${2:-}
done
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
