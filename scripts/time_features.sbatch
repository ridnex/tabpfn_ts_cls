#!/bin/bash
#SBATCH --job-name=time-feat
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Feature construction time only, CPU vs GPU, fast setting (K=256 x 8 members) -> results/time_features.csv
#   sbatch scripts/time_features.sbatch
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
"$PY" scripts/time_features.py --datasets P12 P19 PAM Taxi
