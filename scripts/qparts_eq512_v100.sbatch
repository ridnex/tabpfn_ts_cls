#!/bin/bash
#SBATCH --job-name=qparts-eq512-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# More question PARTS, EQUAL shares: each new part plain / option A / option B = 1/3 each (K=512).
#   transform: raw | change between readings | time gap between readings
#   filter   : all readings | only raw > tau | only raw < tau (tau = random train quantile 10-90% of the sensor)
#   compare  : none | minus same question on the previous window | minus same question on another sensor (z-scored)
# Base draws (sensor, window, stat) identical to the baseline -> paired. Ours 512-8-1, 1 estimator that sees ALL columns
# (all_features, our default since 2026-11-17), GPU features, static, P12 / P19 / PAM, 5 Raindrop splits, one V100.
# Tags k512_m8e1_gpu_v100_qp_{base,eq}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
BASE="--method interval --iv-gpu --iv-k 512 --iv-members 8 --iv-estimators 1"
T=k512_m8e1_gpu_v100_qp
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for V in "base|" "eq|--iv-tr-p 0.6667 --iv-filt-p 0.6667 --iv-cmp-p 0.6667"; do
    name=${V%%|*}; opt=${V#*|}
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $BASE $opt --split $s --tag ${T}_$name
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $BASE $opt --split $s --tag ${T}_$name
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $BASE $opt --split $s --tag ${T}_$name
  done
done
echo "===== all done ($(date -u +%T))"
