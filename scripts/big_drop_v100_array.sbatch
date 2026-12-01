#!/bin/bash
#SBATCH --job-name=big-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=48:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Bigger configs, our setting (Raindrop splits / our 80/10/10 patient splits, static included), V100:
#   ours 512-8   : --iv-k 512 --iv-members 8, TabPFN default estimators (8 per member), GPU features
#   RocketPFN g10: masked, no-norm, 10 groups x 1000 kernels (each its own TabPFN, probabilities averaged)
# Task = dataset (P12 P19 PAM MIMIC3 MIMIC4 EICU); both configs one after the other (one writer per CSV).
# 5 splits x (drop0 + random fixed test sensor drop 10-50%). -> results/raindrop_<ds>.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM MIMIC3 MIMIC4 EICU); ds=${DS[$SLURM_ARRAY_TASK_ID]}
if [ "$ds" = P12 ]; then RUN="scripts/eval_raindrop_p12.py"; else RUN="scripts/eval_raindrop.py --dataset $ds"; fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for MT in "interval --iv-gpu --iv-k 512 --iv-members 8|k512_m8_gpu_v100" \
          "rocketpfn --rocket-no-norm --rocket-masked --groups 10|masked_g10_gpu_v100"; do
  IFS='|' read -r M T <<< "$MT"
  for s in 1 2 3 4 5; do
    echo "===== $T $ds split $s ratio 0 ($(date -u +%T))"
    PYTHONPATH=src "$PY" $RUN --method $M --split $s --tag ${T}_drop0 || echo "FAILED $T split $s ratio 0"
    for r in 10 20 30 40 50; do
      echo "===== $T $ds split $s ratio $r% ($(date -u +%T))"
      PYTHONPATH=src "$PY" $RUN --method $M --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
        --tag ${T}_rdrop$r || echo "FAILED $T split $s ratio $r"
    done
  done
done
echo "===== all done ($(date -u +%T))"
