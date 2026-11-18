#!/bin/bash
#SBATCH --job-name=prof-compare
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Full timing profile (feat / TabPFN prep / S1 / S2 / S3 / dec / others) + split-1 AUROC/AUPRC,
# P12 + P19 Raindrop split 1 -> results/profile_stages.csv:
#   ours 256-8-1 with GPU features, ours 256-8-1 with CPU features, RocketPFN no-norm (10 x 1000 kernels, 8 est)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
A=(--exps full --datasets P12,P19)
"$PY" scripts/profile_stages.py "${A[@]}" --method interval_gpu --k 256 --members 8 --estimators 1
"$PY" scripts/profile_stages.py "${A[@]}" --method interval --k 256 --members 8 --estimators 1
"$PY" scripts/profile_stages.py "${A[@]}" --method rocketpfn_nonorm --members 10
