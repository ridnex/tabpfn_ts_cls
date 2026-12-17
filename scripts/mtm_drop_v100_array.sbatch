#!/bin/bash
#SBATCH --job-name=mtm-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-24
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM hidden-sensor test (0, 10..50 %), scripts/mtm_drop.py; task = (dataset, split): 0-4 P12, 5-9 P19 (saved checkpoints),
# 10-14 PAM, 15-19 MIMIC3, 20-24 EICU (trained here). -> results/raindrop_{ds}.csv, mtm_v100_{drop0|rdropNN}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DSS=(P12 P19 PAM MIMIC3 EICU); i=$SLURM_ARRAY_TASK_ID; DS=${DSS[$((i / 5))]}; s=$((i % 5 + 1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $s"
"$PY" scripts/mtm_drop.py --dataset $DS --split $s --tag v100 || { echo "FAILED $DS split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
