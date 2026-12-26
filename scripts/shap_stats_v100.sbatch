#!/bin/bash
#SBATCH --job-name=shap-stats-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Appendix Experiment 2: exact Shapley values of the 7 statistic groups for ours 256-8-1 (scripts/shap_stats.py).
# Usage: sbatch scripts/shap_stats_v100.sbatch <P12|P19|PAM> [extra shap_stats.py flags]
# 5 Raindrop splits, 500 random test rows per split, 10 training rows per test row, 128 sets, 8 members.
# -> results/shap_stats/<ds>.csv + <ds>_split<k>.npz (done splits are skipped on resubmit)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=${1:?dataset P12|P19|PAM}; shift
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS $*"
"$PY" scripts/shap_stats.py --dataset $DS "$@"; rc=$?
echo "===== done rc=$rc ($(date -u +%T))"; exit $rc
