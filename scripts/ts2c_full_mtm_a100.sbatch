#!/bin/bash
#SBATCH --job-name=ts2c-full-mtm-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=gpu203-02-r
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TimeSen2Crop context-size test, MTM: FULL train pool (822,843), val = the dataset's val tile 33TWN (116,369, early stopping),
# test tile 33UVP, split 1, no discarding (0 % only) -> results/raindrop_ts2c.csv (mtm_a100_full_drop0)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)  host: $(hostname)  $(date -u +%T)"
"$PY" scripts/mtm_drop.py --dataset TS2C --split 1 --tag a100 --full-train --levels 0
echo "===== done ($(date -u +%T))"
