#!/bin/bash
#SBATCH --job-name=ts2c-full-rm-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=gpu203-02-r
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --array=0
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TimeSen2Crop context-size test, same as ours (scripts/ts2c_full_a100.sbatch): FULL train pool, split 1, test tile 33UVP.
# task 0 = RocketPFN masked g1 -> results/raindrop_ts2cf.csv (tag masked_g1_gpu_a100_full)
# task 1 = MTM, trained once (val = 200/class held out of the train pool), tested at 0 and 1-5 hidden bands
#          -> results/raindrop_ts2c.csv (mtm_a100_full_{drop0|rdropNN})
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)  host: $(hostname)  task $SLURM_ARRAY_TASK_ID  $(date -u +%T)"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  "$PY" scripts/eval_raindrop.py --dataset TS2CF --split 1 \
    --method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_a100_full
else
  "$PY" scripts/mtm_drop.py --dataset TS2C --split 1 --tag a100 --full-train
fi
echo "===== done ($(date -u +%T))"
