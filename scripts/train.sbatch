#!/bin/bash
#SBATCH --job-name=tsfm-train
# A100 only: torch 2.11+cu128 has no sm_70 kernels. Don't set --partition,
# Ibex routes GPU jobs from --gres + --time.
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out

# Usage: sbatch scripts/train.sbatch configs/phaseA.yaml
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "=== node: $(hostname)  config: $1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -m tsfm.train --config "$1"
