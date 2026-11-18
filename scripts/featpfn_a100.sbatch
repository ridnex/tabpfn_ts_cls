#!/bin/bash
#SBATCH --job-name=featpfn-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Other ts -> table -> TabPFN methods, NO filling, TabPFN-3 fully default (8 est, auto-scaling on), static,
# P12 / P19, 5 Raindrop splits, one A100:
#   masht   : MASHT masked MultiRocket + Hydra, budget 2000 (1000 / 1000)
#   ts2_c22 : TS2TabPFN catch22 per sensor on real readings (computed once per dataset, cached)
# Tags *_a100 -> results/raindrop_{p12,p19}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for DS in P12 P19; do
  for s in 1 2 3 4 5; do
    echo "===== $DS split $s ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset $DS --split $s --method ts2_c22 --tag a100
    PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset $DS --split $s --method masht --tag a100
  done
done
echo "===== all done ($(date -u +%T))"
