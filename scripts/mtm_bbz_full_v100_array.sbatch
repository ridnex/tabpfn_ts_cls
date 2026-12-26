#!/bin/bash
#SBATCH --job-name=mtm-bbz-full-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=1-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM on Backblaze drives (scripts/mtm_drop.py, P12 settings, ALL train rows, --full-train), task = split;
# hidden test days 0, 10..50 % -> results/raindrop_bbz.csv, mtm_v100_full_{drop0|odropNN}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=BBZ; s=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $s"
"$PY" scripts/mtm_drop.py --dataset $DS --split $s --tag v100 --full-train || { echo "FAILED $DS split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
