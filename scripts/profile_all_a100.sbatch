#!/bin/bash
#SBATCH --job-name=prof-all
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Per-stage timing (feat / TabPFN prep / S1 / S2 / S3 / dec / others), split 1, with static, one node:
# flat | RocketPFN no-norm (10 x 8 est) | ours 512-8-8 GPU | ours 256-8-1 GPU | ours 256-8-1 CPU feats
# on P12, P19, PN12 -> results/profile_stages.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
A=(--exps full --datasets P12,P19,PN12)
"$PY" scripts/profile_stages.py "${A[@]}" --method interval_gpu --k 256 --members 8 --estimators 1
"$PY" scripts/profile_stages.py "${A[@]}" --method interval --k 256 --members 8 --estimators 1
"$PY" scripts/profile_stages.py "${A[@]}" --method interval_gpu --k 512 --members 8
"$PY" scripts/profile_stages.py "${A[@]}" --method flat --members 1
"$PY" scripts/profile_stages.py "${A[@]}" --method rocketpfn_nonorm --members 10
echo "===== all done"
