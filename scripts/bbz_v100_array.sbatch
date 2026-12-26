#!/bin/bash
#SBATCH --job-name=bbz-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --array=1-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Backblaze drives "fails in next 90 days" (scripts/prep_bbz.py), task = split: ours 256-8-1 vs RocketPFN masked g1.
# Full data first, then 10-50% of each TEST drive's observed days hidden, all 12 channels at once (--drop-obs, as Kansas).
# -> results/raindrop_bbz.csv, tags *_v100 | *_v100_odrop<r>
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
IV="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100"
RM="--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100"
s=$SLURM_ARRAY_TASK_ID; E="scripts/eval_raindrop.py --dataset BBZ --split $s"
"$PY" $E $IV; "$PY" $E $RM
for r in 10 20 30 40 50; do
  echo "===== split $s hidden days $r% ($(date -u +%T))"
  for M in "$IV" "$RM"; do "$PY" $E ${M}_odrop$r --drop-obs 0.$r; done
done
echo "===== all done ($(date -u +%T))"
