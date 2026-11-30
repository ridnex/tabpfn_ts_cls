#!/bin/bash
#SBATCH --job-name=mimic3-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=10:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# MIMIC-III IHM 48 h (17 vars x 48 h, static age/sex/height/weight), as P12/P19/PAM:
# ours 256-8-1 vs RocketPFN masked g1, 5 splits x (drop0 + random test sensor drop 10-50%).
# -> results/raindrop_mimic3.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
OURS="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1"; TO=k256_m8e1_gpu_v100
ROCK="--method rocketpfn --rocket-no-norm --rocket-masked --groups 1"; TR=masked_g1_gpu_v100
R="scripts/eval_raindrop.py --dataset MIMIC3"
for MT in "$OURS|$TO" "$ROCK|$TR"; do
  M=${MT%|*}; T=${MT#*|}
  for s in 1 2 3 4 5; do
    echo "===== $T split $s ratio 0 ($(date -u +%T))"
    PYTHONPATH=src "$PY" $R $M --split $s --tag ${T}_drop0 || exit 1
    for r in 10 20 30 40 50; do
      echo "===== $T split $s ratio $r% ($(date -u +%T))"
      PYTHONPATH=src "$PY" $R $M --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
        --tag ${T}_rdrop$r || exit 1
    done
  done
done
echo "===== all done ($(date -u +%T))"
