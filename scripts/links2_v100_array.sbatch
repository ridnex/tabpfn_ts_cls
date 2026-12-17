#!/bin/bash
#SBATCH --job-name=links2-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Link-break follow-ups (scripts/eval_prior.py --exp links2): both-sides fake world, dose curve,
# time / stat blocks, values-only, no-count, + record length. Array: 0-4 = P12 split 1-5, 5-9 = P19.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 5 ]; then DS=P12; else DS=P19; fi
S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  links2 $DS split $S"
"$PY" scripts/eval_prior.py --exp links2 --dataset $DS --split $S
