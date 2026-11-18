#!/bin/bash
#SBATCH --job-name=featpfn-mrfull-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TS2TabPFN MultiROCKET-TabPFN at the paper's (aeon default) size: masked MultiRocket n_kernels=6250
# (49,728 features), NO filling, TabPFN-3 fully default (8 est, auto-scaling on -> ~250 estimators),
# static, P12 / P19, 5 Raindrop splits, one A100. Tag ts2_mr_full_a100.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for DS in P12 P19; do
  for s in 1 2 3 4 5; do
    echo "===== $DS split $s ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset $DS --split $s --method ts2_mr --mr-kernels 6250 --tag full_a100
  done
done
echo "===== all done ($(date -u +%T))"
