#!/bin/bash
#SBATCH --job-name=ts2c-full-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=48:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# V100 copy of the A100 TimeSen2Crop full-context runs (both kept; whichever finishes first is used).
# FULL train pool 822,843, test tile 33UVP 133,419, split 1, nothing hidden.
# task 0 = ours 256-8-1, task 1 = RocketPFN masked g1 -> results/raindrop_ts2cf.csv (*_gpu_v100_full)
# task 2 = MTM (val = tile 33TWN, own folder TS2Cfull_v100) -> results/raindrop_ts2c.csv (mtm_v100_full_drop0)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)  host: $(hostname)  task $SLURM_ARRAY_TASK_ID  $(date -u +%T)"
case $SLURM_ARRAY_TASK_ID in
  0) "$PY" scripts/eval_raindrop.py --dataset TS2CF --split 1 \
       --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100_full ;;
  1) "$PY" scripts/eval_raindrop.py --dataset TS2CF --split 1 \
       --method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100_full ;;
  2) "$PY" scripts/mtm_drop.py --dataset TS2C --split 1 --tag v100 --full-train --levels 0 --run-suffix _v100 ;;
esac
echo "===== done ($(date -u +%T))"
