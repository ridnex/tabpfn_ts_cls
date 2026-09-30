#!/bin/bash
#SBATCH --job-name=tsfm-ucr
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out

# Usage: sbatch scripts/eval_ucr.sbatch [CKPT] [TAG]
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
CKPT="${1:-runs/phaseB/best.pt}"; TAG="${2:-phaseB}"
echo "=== node: $(hostname)  ckpt: $CKPT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" scripts/eval_ucr.py --ckpt "$CKPT" --tag "$TAG"
