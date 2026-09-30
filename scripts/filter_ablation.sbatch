#!/bin/bash
#SBATCH --job-name=s0-ablation
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Stage 0 knockouts on UCR: random vs trainable bank, per stat.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/filter_ablation.py --ckpt runs/stage0_512_B/best.pt --resamples 0-4
