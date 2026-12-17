#!/bin/bash
#SBATCH --job-name=paired-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-14
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Exp 3 "paired TabITS" (scripts/eval_paired.py): r -> (r + sig z, sig z), width control, noise reference.
# Array: 0-4 = P12 split 1-5, 5-9 = P19, 10-14 = PAM. -> results/paired_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM); DS=${DSS[$((i / 5))]}
S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $S"
"$PY" scripts/eval_paired.py --dataset $DS --split $S
