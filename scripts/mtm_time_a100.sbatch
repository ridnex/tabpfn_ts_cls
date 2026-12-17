#!/bin/bash
#SBATCH --job-name=mtm-time-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM (authors' code + settings) full training with timing, 5 Raindrop splits, one dataset per task -> results/mtm_timing.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DSS=(P12 P19); DS=${DSS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS"
rc=0
for s in 1 2 3 4 5; do
  "$PY" scripts/mtm_time.py --dataset $DS --split $s || { echo "FAILED $DS split $s"; rc=1; }
done
echo "===== done ($(date -u +%T))"; exit $rc
