#!/bin/bash
#SBATCH --job-name=gsnfsplit-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=8:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TabITS-256 default (K=256, M=8, 1 estimator, all columns, lmin 3, static, NaN kept) on P12 / P19 with
# GSNF-style splits (5 random 80/10/10, seeds 1-5, not stratified; scripts/prep_gsnf_splits.py).
# Complete data only, train = context, val unused, no tuning. -> results/gsnfsplit_{p12,p19}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19); ds=${DS[$SLURM_ARRAY_TASK_ID]}; lo=$(echo $ds | tr A-Z a-z)
if [ "$ds" = P12 ]; then RUN="scripts/eval_raindrop_p12.py"; else RUN="scripts/eval_raindrop.py --dataset $ds"; fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-lmin 3"
for s in 1 2 3 4 5; do
  echo "===== $ds split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" $RUN $M --split $s --split-file data/raindrop_$lo/${lo}_gsnf_splits.npz \
    --tag k256_m8e1_gpu_gsnf_v100 || exit 1
done
echo "===== all done ($(date -u +%T))"
