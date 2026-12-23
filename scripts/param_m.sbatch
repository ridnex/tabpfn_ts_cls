#!/bin/bash
#SBATCH --job-name=param-M
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Parameter M: ours K=256, 1 estimator, GPU feats, static; M = 1/4/8/16; P12 + P19, 5 Raindrop splits, one A100.
# One fresh process per split (cold M1 -> startup cost), then warm M runs. See scripts/param_m.py.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for ds in P12 P19; do
    echo "===== $ds split $s ($(date -u +%T))"
    "$PY" scripts/param_m.py --dataset $ds --split $s
  done
done
echo "===== all done ($(date -u +%T))"
