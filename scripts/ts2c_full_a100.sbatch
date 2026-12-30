#!/bin/bash
#SBATCH --job-name=ts2c-full-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=gpu203-02-r
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TimeSen2Crop context-size test: ours 256-8-1 with the FULL train pool (822,843 pixels, all train tiles)
# vs the 30k class-balanced samples. Same test tile 33UVP (133,419), nothing hidden. 1 run only.
# data: scripts/prep_ts2c.py --full -> data/timesen2crop/ts2c_full.npz (key TS2CF) -> results/raindrop_ts2cf.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)  host: $(hostname)  $(date -u +%T)"
"$PY" scripts/eval_raindrop.py --dataset TS2CF --split 1 \
  --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_a100_full
echo "===== done ($(date -u +%T))"
