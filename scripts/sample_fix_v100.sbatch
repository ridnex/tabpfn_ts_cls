#!/bin/bash
#SBATCH --job-name=sample-fix-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Rerun the 2 RocketPFN sampling rows lost by simultaneous CSV appends (draw 0 only):
# task 0: P12 split 1 frac 0.01; task 1: MIMIC3 split 3 frac 0.25. -> results/sample_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
export PYTHONPATH="$PROJ/src:$PROJ/scripts:$PYTHONPATH"
DS=(P12 MIMIC3); S=(1 3); F=(0.01 0.25); i=$SLURM_ARRAY_TASK_ID
"$PY" scripts/eval_sample.py --dataset ${DS[$i]} --split ${S[$i]} --method rocketpfn --fracs ${F[$i]} --draws 1 || { echo FAILED; exit 1; }
