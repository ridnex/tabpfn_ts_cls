#!/bin/bash
#SBATCH --job-name=drop-m1-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Variable discarding with ours 256-1-1 (K=256, M=1 member, 1 estimator, all features, GPU feats, static).
# KEDGN / DBGL protocol (same as drop_random_v100.sbatch): uniformly RANDOM fixed sensor set (seed = split,
# nested over ratios), NaN on test, train untouched. Ratios 0 / 10..50 %, P12 / P19 / PAM, 5 splits, V100.
# Tags interval_k256_m1e1_gpu_v100_drop0 | _rdrop<r> -> compare with interval_k256_m8e1_gpu_v100_*.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
IV="--method interval --iv-gpu --iv-k 256 --iv-members 1 --iv-estimators 1"
for s in 1 2 3 4 5; do
  for r in 0 10 20 30 40 50; do
    echo "===== split $s ratio $r% ($(date -u +%T))"
    if [ "$r" = 0 ]; then D="--split $s"; T=k256_m1e1_gpu_v100_drop0
    else D="--split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}")"; T=k256_m1e1_gpu_v100_rdrop$r; fi
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $IV $D --tag $T
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $IV $D --tag $T
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $IV $D --tag $T
  done
done
echo "===== all done ($(date -u +%T))"
