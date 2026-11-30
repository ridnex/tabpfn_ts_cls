#!/bin/bash
#SBATCH --job-name=rocket-1ch-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# RocketPFN masked, 1 group, 1000 kernels, SINGLE-CHANNEL kernels (each kernel on 1 uniform random channel,
# no channel mixing), no-norm, GPU. Task = dataset (P12 / P19 / PAM), 5 Raindrop splits, static included.
# Ratio 0 (drop0) + uniformly RANDOM sensor drop on test 10-50% (same protocol as drop_random_v100.sbatch).
# -> results/raindrop_{ds}.csv, rocketpfn_masked_1ch_g1_gpu_v100_{drop0, rdrop10..50}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); ds=${DS[$SLURM_ARRAY_TASK_ID]}
if [ "$ds" = P12 ]; then RUN="scripts/eval_raindrop_p12.py"; else RUN="scripts/eval_raindrop.py --dataset $ds"; fi
M="--method rocketpfn --rocket-no-norm --rocket-masked --rocket-single-channel --groups 1"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for s in 1 2 3 4 5; do
  echo "===== $ds split $s ratio 0 ($(date -u +%T))"
  PYTHONPATH=src "$PY" $RUN $M --split $s --tag masked_1ch_g1_gpu_v100_drop0 || exit 1
  for r in 10 20 30 40 50; do
    echo "===== $ds split $s ratio $r% ($(date -u +%T))"
    PYTHONPATH=src "$PY" $RUN $M --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
      --tag masked_1ch_g1_gpu_v100_rdrop$r || exit 1
  done
done
echo "===== all done ($(date -u +%T))"
