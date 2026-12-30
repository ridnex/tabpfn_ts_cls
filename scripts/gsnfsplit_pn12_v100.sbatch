#!/bin/bash
#SBATCH --job-name=gsnf-pn12-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=1:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TabITS-256 default (K=256, M=8, 1 estimator, all columns, lmin 3, static, NaN kept) on PhysioNet12 (set-a) with
# GSNF-style splits (5 random 80/10/10, seeds 1-5, not stratified). Complete data, train = context, val unused.
# -> results/gsnfsplit_pn12.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-lmin 3"
for s in 1 2 3 4 5; do
  echo "===== PN12 split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PN12 $M --split $s \
    --split-file data/physionet2012/pn12_gsnf_splits.npz --tag k256_m8e1_gpu_gsnf_v100 || exit 1
done
echo "===== all done ($(date -u +%T))"
