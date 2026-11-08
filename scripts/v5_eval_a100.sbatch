#!/bin/bash
#SBATCH --job-name=v5-eval-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# v5/v6 Phase 1 student on A100: P19 split 1 + Taxi (interval K512 x 8: accuracy + total time,
# tag ${TAG}_a100), then per-stage timing (profile_stages.py) on P19 and Taxi (1 member).
#   sbatch --export=ALL,CK=runs/distill_v6a/best.ckpt,TAG=v6a_p1 scripts/v5_eval_a100.sbatch
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ckpt: $CK  tag: ${TAG}_a100"
"$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split 1 --tag "${TAG}_a100" --student "$CK"
"$PY" scripts/eval_pyr.py --method interval --dataset Taxi --tag "${TAG}_a100" --student "$CK"
"$PY" scripts/profile_stages.py --exps rows --rows 10000,all --student "$CK"
"$PY" scripts/profile_stages.py --exps pyr --pyr Taxi --pyr-members 1 --student "$CK"
