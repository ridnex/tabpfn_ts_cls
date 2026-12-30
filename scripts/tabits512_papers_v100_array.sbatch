#!/bin/bash
#SBATCH --job-name=t512-papers-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=3:00:00
#SBATCH --array=0-7
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TabITS-512-8-8 (--iv-k 512 --iv-members 8, TabPFN default 8 estimators, all columns, lmin 3, static, NaN kept),
# complete data only, train = context, val unused, no tuning. Two paper settings:
#   DBGL (tasks 0-3): KEDGN/DBGL one fixed split, 5 seeds (row split k+1, --iv-seed k): P12, P19, PhysioNet12, MIMIC-III
#   GSNF (tasks 4-7): 5 random 80/10/10 splits (seeds 1-5, not stratified): P12, P19, PhysioNet12, eICU (IVP-VAE data)
# -> results/kedgnsplit_{p12,p19,pn12}.csv, raindrop_mimic3k.csv, gsnfsplit_{p12,p19,pn12}.csv, raindrop_eicuv.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
T=(P12 P19 PN12 MIMIC3K P12 P19 PN12 EICUV); ds=${T[$SLURM_ARRAY_TASK_ID]}
if [ $SLURM_ARRAY_TASK_ID -lt 4 ]; then ST=kedgn; else ST=gsnf; fi
case $ds in
  P12)  RUN="scripts/eval_raindrop_p12.py"; SF="--split-file data/raindrop_p12/p12_${ST}_splits.npz" ;;
  P19)  RUN="scripts/eval_raindrop.py --dataset P19"; SF="--split-file data/raindrop_p19/p19_${ST}_splits.npz" ;;
  PN12) RUN="scripts/eval_raindrop.py --dataset PN12"; SF="--split-file data/physionet2012/pn12_${ST}_splits.npz" ;;
  *)    RUN="scripts/eval_raindrop.py --dataset $ds"; SF="" ;;  # MIMIC3K / EICUV: the npz's own splits
esac
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ST $ds"
M="--method interval --iv-gpu --iv-k 512 --iv-members 8 --iv-lmin 3"
for k in 0 1 2 3 4; do
  if [ $ST = kedgn ]; then SEED="--iv-seed $k"; else SEED=""; fi
  echo "===== $ST $ds run $((k + 1)) ($(date -u +%T))"
  PYTHONPATH=src "$PY" $RUN $M --split $((k + 1)) $SEED $SF --tag k512_m8e8_gpu_${ST}_v100 || exit 1
done
echo "===== all done ($(date -u +%T))"
