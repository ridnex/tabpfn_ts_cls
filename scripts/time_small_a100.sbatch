#!/bin/bash
#SBATCH --job-name=time-small-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# End-to-end time of ours 256-8-1 (+ XGBoost on the same table) on 5/10/25/50/100% of the train patients,
# split 1, P12 + P19, one A100 node; every run a fresh process, 3 repeats. -> results/small_time.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
"$PY" scripts/time_small.py --dataset P12 --frac 0.05 --rep -1 >/dev/null 2>&1  # warm the file cache (discarded below)
for DS in P12 P19; do
  for F in 0.05 0.1 0.25 0.5 1; do
    for M in tabpfn3 xgboost; do
      for R in 1 2 3; do
        "$PY" scripts/time_small.py --dataset $DS --frac $F --model $M --rep $R 2>&1 | grep "^dataset" || echo "FAILED $DS $F $M $R"
      done
    done
  done
done
echo "===== done ($(date -u +%T))"
