#!/bin/bash
#SBATCH --job-name=rocket-maxint-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Two RocketPFN masked g1 variants (1000 aeon kernels, no-norm, NaN kept, GPU), static included:
#   maxonly : ppv dropped, 1 column (max) per kernel -> 1000 columns + static
#   rint    : each kernel slides only inside its own fixed random interval [a, b) (length log-uniform in
#             [max(span, L/64, 3), L]), ppv + max over those positions -> 2000 columns + static
# Task = dataset (P12 / P19 / PAM); both variants run one after the other (one writer per results CSV).
# 5 Raindrop splits x (drop0 + random test sensor drop 10-50%).
# -> results/raindrop_{ds}.csv, rocketpfn_masked_g1_{maxonly,rint}_gpu_v100_{drop0, rdrop10..50}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); ds=${DS[$SLURM_ARRAY_TASK_ID]}
if [ "$ds" = P12 ]; then RUN="scripts/eval_raindrop_p12.py"; else RUN="scripts/eval_raindrop.py --dataset $ds"; fi
B="--method rocketpfn --rocket-no-norm --rocket-masked --groups 1"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for V in maxonly rint; do
  if [ $V = maxonly ]; then X="--rocket-stats max"; else X="--rocket-intervals"; fi
  for s in 1 2 3 4 5; do
    echo "===== $V $ds split $s ratio 0 ($(date -u +%T))"
    PYTHONPATH=src "$PY" $RUN $B $X --split $s --tag masked_g1_${V}_gpu_v100_drop0 || exit 1
    for r in 10 20 30 40 50; do
      echo "===== $V $ds split $s ratio $r% ($(date -u +%T))"
      PYTHONPATH=src "$PY" $RUN $B $X --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
        --tag masked_g1_${V}_gpu_v100_rdrop$r || exit 1
    done
  done
done
echo "===== all done ($(date -u +%T))"
