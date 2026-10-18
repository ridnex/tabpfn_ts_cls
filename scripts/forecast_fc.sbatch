#!/bin/bash
#SBATCH --job-name=fc
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100|a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Forecasting version of the interval method (ETTh1 local / P12 global) + TabPFN-TS.
# Usage: sbatch --job-name=fc-ett-iv scripts/forecast_fc.sbatch "scripts/forecast_ett.py --method interval --mode MS" ["second command" ...]
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh  # picks the V100 env on V100
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
rc=0
for cmd in "$@"; do
    echo "===== $cmd  ($(date -u +%F' '%H:%M:%S) UTC)"
    $PY $cmd || rc=1
done
echo "===== done rc=$rc ($(date -u +%F' '%H:%M:%S) UTC)"
exit $rc
