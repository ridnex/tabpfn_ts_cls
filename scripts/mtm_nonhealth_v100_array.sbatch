#!/bin/bash
#SBATCH --job-name=mtm-nh-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=10:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM on non-health data (scripts/mtm_drop.py): task 0-4 KGS (hidden months 0, 10..50 %), 5-9 TS2C (hidden bands 0..5).
# -> results/raindrop_{kgs,ts2c}.csv, mtm_v100_{drop0|odropNN|rdropNN}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DSS=(KGS TS2C); i=$SLURM_ARRAY_TASK_ID; DS=${DSS[$((i / 5))]}; s=$((i % 5 + 1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $s"
"$PY" scripts/mtm_drop.py --dataset $DS --split $s --tag v100 || { echo "FAILED $DS split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
