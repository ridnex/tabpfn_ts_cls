#!/bin/bash
#SBATCH --job-name=table-analysis-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Ours 256-8-1 (all features) vs RocketPFN masked g1, P12 / P19, 5 Raindrop splits, static included:
# 1) each column alone -> AUROC, 2) column-to-column Spearman, 3) test -> train attention in TabPFN-3.
# -> results/table_analysis/{summary.csv, summary_5splits.csv, p12_tables.png, p19_tables.png, *_s*.npz}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
rm -f results/table_analysis/summary.csv
for DS in P12 P19; do
  for s in 1 2 3 4 5; do
    echo "===== $DS split $s ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/table_analysis.py --dataset $DS --split $s
  done
done
PYTHONPATH=src "$PY" scripts/table_analysis.py --plot
echo "===== all done ($(date -u +%T))"
