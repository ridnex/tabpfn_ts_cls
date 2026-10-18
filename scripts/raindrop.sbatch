#!/bin/bash
#SBATCH --job-name=rd
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Raindrop protocol (P19 / PAM), one method over the 5 official splits.
# Usage: sbatch --job-name=rd-pam-interval scripts/raindrop.sbatch PAM interval "--iv-k 1024 --tag k1024"
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
for S in 1 2 3 4 5; do
    echo "===== $1 split $S  ($(date -u +%F' '%H:%M:%S) UTC)"
    "$PY" scripts/eval_raindrop.py --dataset "$1" --method "$2" --split "$S" --n-jobs "${SLURM_CPUS_PER_TASK:-6}" ${3:-}
done
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
