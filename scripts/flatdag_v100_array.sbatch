#!/bin/bash
#SBATCH --job-name=flatdag-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Flat-root DAG (scripts/eval_flatdag.py): root = patient series (flat or per channel) -> 256 intervals ->
# 1 stat each [-> 64 stats-of-stats] -> table + static -> TabPFN-3, 8 members. Variants B, A, A2, *_L3.
# Task = dataset (P12 / P19 / PAM), 5 Raindrop splits. -> results/flatdag_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); ds=${DS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for s in 1 2 3 4 5; do
  echo "===== $ds split $s ($(date -u +%T))"
  "$PY" scripts/eval_flatdag.py --dataset $ds --split $s --tag v100 || exit 1
done
echo "===== all done ($(date -u +%T))"
