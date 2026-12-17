#!/bin/bash
#SBATCH --job-name=table-analysis-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Exp 2: default table (256-8-1 questions + static), split 1, P12 and P19: missingness, Spearman
# correlations (pairwise complete + full columns only, with label), XGBoost TreeSHAP by sensor / stat / window.
# -> results/table_analysis/{p12,p19}_s1/
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
rc=0
for DS in P12 P19; do
  echo "===== $DS ($(date -u +%T))"
  "$PY" scripts/table_analysis.py --dataset $DS --split 1 --members 8 || { echo "FAILED $DS"; rc=1; }
done
echo "===== done ($(date -u +%T))"; exit $rc
