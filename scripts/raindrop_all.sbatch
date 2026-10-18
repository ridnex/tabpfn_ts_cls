#!/bin/bash
#SBATCH --job-name=rd-all
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=05:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Raindrop protocol (P12, P19, PAM): one interval setting over the 5 official splits,
# then clean timing of the same setting on split 1 (scripts/time_raindrop.py).
# Usage: sbatch --job-name=rd-all-ext512 scripts/raindrop_all.sbatch "--iv-k 512 --iv-stats ext --tag k512_ext" interval_k512_ext
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
for S in 1 2 3 4 5; do
    echo "===== P12 split $S  ($(date -u +%F' '%H:%M:%S) UTC)"
    "$PY" scripts/eval_raindrop_p12.py --method interval --split "$S" --n-jobs 6 $1
done
for D in PAM P19; do
    for S in 1 2 3 4 5; do
        echo "===== $D split $S  ($(date -u +%F' '%H:%M:%S) UTC)"
        "$PY" scripts/eval_raindrop.py --dataset "$D" --method interval --split "$S" --n-jobs 6 $1
    done
done
echo "===== timing $2  ($(date -u +%F' '%H:%M:%S) UTC)"
"$PY" scripts/time_raindrop.py --methods "$2" --repeats 3
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
