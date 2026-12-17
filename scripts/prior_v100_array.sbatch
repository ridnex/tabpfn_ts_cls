#!/bin/bash
#SBATCH --job-name=prior-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --array=0-29
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Does the synthetic prior matter for our 256-8-1 table? (scripts/eval_prior.py)
# Array: exp = i / 10 (0 small-data, 1 link-break, 2 TabICL), dataset = (i % 10) / 5 (P12, P19),
# split = i % 5 + 1. -> results/prior_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
EXPS=(small links tabicl); EXP=${EXPS[$((i / 10))]}
if [ $(( (i % 10) / 5 )) -eq 0 ]; then DS=P12; else DS=P19; fi
S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $EXP $DS split $S"
"$PY" scripts/eval_prior.py --exp $EXP --dataset $DS --split $S
