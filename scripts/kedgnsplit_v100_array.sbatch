#!/bin/bash
#SBATCH --job-name=kedgnsplit-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=6:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TabITS-256 default (K=256, M=8, 1 estimator, all columns, lmin 3, static, NaN kept) on KEDGN / DBGL's ONE fixed
# split per dataset (scripts/prep_kedgn_splits.py), 5 seeds: row "split" k+1 = same split, --iv-seed k (k = 0..4;
# seed 0 = our default questions). Complete data only, train = context, val unused, no tuning.
# Task = dataset (P12 / P19 / PhysioNet set-a) -> results/kedgnsplit_{p12,p19,pn12}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PN12); ds=${DS[$SLURM_ARRAY_TASK_ID]}
case $ds in
  P12)  RUN="scripts/eval_raindrop_p12.py"; SF=data/raindrop_p12/p12_kedgn_splits.npz ;;
  P19)  RUN="scripts/eval_raindrop.py --dataset P19"; SF=data/raindrop_p19/p19_kedgn_splits.npz ;;
  PN12) RUN="scripts/eval_raindrop.py --dataset PN12"; SF=data/physionet2012/pn12_kedgn_splits.npz ;;
esac
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-lmin 3"
for k in 0 1 2 3 4; do
  echo "===== $ds seed $k ($(date -u +%T))"
  PYTHONPATH=src "$PY" $RUN $M --split $((k + 1)) --iv-seed $k --split-file $SF --tag k256_m8e1_gpu_kedgn_v100 || exit 1
done
echo "===== all done ($(date -u +%T))"
