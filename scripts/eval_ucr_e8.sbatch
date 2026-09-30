#!/bin/bash
#SBATCH --job-name=tsfm-ucr-e8
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/eval_ucr.py --ckpt runs/phaseB/best.pt --tag phaseB_e8 \
    --n-estimators 8 --resample 0 --out "$PROJ/results/ucr_phaseB_e8.csv"
