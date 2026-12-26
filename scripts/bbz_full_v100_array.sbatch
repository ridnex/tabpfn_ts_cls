#!/bin/bash
#SBATCH --job-name=bbz-full-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Backblaze FULL context (all ~270k train drives, --full-train; scripts/prep_bbz.py). Task 0-4 = ours split 1-5,
# 5-9 = RocketPFN split 1-5 (separate tasks: a RocketPFN failure never stops ours). Full data, then 10-50% of each
# TEST drive's observed days hidden (--drop-obs). -> results/raindrop_bbz.csv, tags *_v100_full | *_v100_full_odrop<r>
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
i=$SLURM_ARRAY_TASK_ID; s=$((i % 5 + 1))
if [ $i -lt 5 ]; then M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100_full"
else M="--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_full"; fi
E="scripts/eval_raindrop.py --dataset BBZ --split $s --full-train"
echo "===== split $s full data ($(date -u +%T))"; "$PY" $E $M || echo "FAILED split $s full data"
for r in 10 20 30 40 50; do
  echo "===== split $s hidden days $r% ($(date -u +%T))"
  "$PY" $E ${M}_odrop$r --drop-obs 0.$r || echo "FAILED split $s hidden $r%"
done
echo "===== all done ($(date -u +%T))"
