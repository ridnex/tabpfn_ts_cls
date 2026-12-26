#!/bin/bash
#SBATCH --job-name=lmin3-pam-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Ours 256-8-1 GPU (same args as drop_random_v100 IV), PAM only, shortest window fixed to min(L, 3) instead of
# max(3, L/64) (PAM L = 600: 9 -> 3; P12 / P19 unchanged so not run). 5 splits x (drop0 + random test drop 10-50%).
# Baseline: interval_k256_m8e1_gpu_v100_{drop0, rdrop10..50}. -> interval_k256_m8e1_gpu_lmin3_v100_*
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-lmin 3"
for s in 1 2 3 4 5; do
  echo "===== split $s ratio 0 ($(date -u +%T))"
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $M --split $s --tag k256_m8e1_gpu_lmin3_v100_drop0 || exit 1
  for r in 10 20 30 40 50; do
    echo "===== split $s ratio $r% ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $M --split $s --drop-mode random \
      --drop-ratio $(awk "BEGIN{print $r/100}") --tag k256_m8e1_gpu_lmin3_v100_rdrop$r || exit 1
  done
done
echo "===== all done ($(date -u +%T))"
