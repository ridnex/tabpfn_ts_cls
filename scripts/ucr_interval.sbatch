#!/bin/bash
#SBATCH --job-name=ucr-interval
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Interval method on the 92 UCR datasets; resumes per dataset; report vs flat / RocketPFN.
# Usage: RS="0" sbatch scripts/ucr_interval.sbatch ucr_interval_k512 ["extra eval_pyr flags"]
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
for R in ${RS:-0}; do
    echo "===== resample $R  ($(date -u +%F' '%H:%M:%S) UTC)"
    "$PY" scripts/eval_ucr_interval.py --resample "$R" --out "results/$1/resample_$(printf %02d "$R").csv" ${2:-}
done
"$PY" scripts/stage0_report.py "results/$1"
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
