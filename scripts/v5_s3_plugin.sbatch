#!/bin/bash
#SBATCH --job-name=v5-s3-plugin
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# v5 Phase 3 init choice (no training): teacher Stage 1 + 2 + linear Stage 3 of v4 / v2b
# (scripts/v4_swap_export.py --s3-from) on P19 split 1, interval K512 x 8 -> results/raindrop_p19.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for n in v4 v2b; do
  "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split 1 --tag "plugin_teacherS12_${n}S3" \
        --student "runs/distill_v5_swap/swap_teacherS12_${n}S3.ckpt"
done
