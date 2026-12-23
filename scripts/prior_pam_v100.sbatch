#!/bin/bash
#SBATCH --job-name=prior-pam-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Small-train test on PAM (same as P12/P19 in prior_v100_array.sbatch): stratified random 5/10/25/50% of
# the train segments (3 draws each) + 100% once, test unchanged. Ours 256-8-1 TabPFN-3 only, no XGBoost.
# split = array index + 1. -> results/prior_pam.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
S=$(( SLURM_ARRAY_TASK_ID + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  PAM split $S"
"$PY" scripts/eval_prior.py --exp small --dataset PAM --split $S --models tabpfn3
