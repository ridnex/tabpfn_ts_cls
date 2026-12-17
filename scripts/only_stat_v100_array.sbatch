#!/bin/bash
#SBATCH --job-name=only-stat-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Single-stat questions: ours 256-8-1 (GPU features, 1 estimator sees all columns, static), but every
# question asks ONE stat (same sensors / windows as the default draw). 5 Raindrop splits.
# Array: 0-2 = P12 max / mean / range, 3-5 = P19 max / mean / range. range = (max - min) / count.
# Tags interval_k256_m8e1_gpu_only{stat}_v100 -> results/raindrop_{p12,p19}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
STATS=(max mean range); ST=${STATS[$((i % 3))]}
if [ $i -lt 3 ]; then DS=P12; E=(scripts/eval_raindrop_p12.py); else DS=P19; E=(scripts/eval_raindrop.py --dataset P19); fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS only $ST"
rc=0
for s in 1 2 3 4 5; do
  echo "===== $DS $ST split $s ($(date -u +%T))"
  "$PY" "${E[@]}" --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 \
    --iv-only-stat $ST --split $s --tag k256_m8e1_gpu_only${ST}_v100 || { echo "FAILED $DS $ST split $s"; rc=1; }
done
echo "===== done ($(date -u +%T))"; exit $rc
