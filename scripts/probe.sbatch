#!/bin/bash
#SBATCH --job-name=tsfm-probe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Usage: sbatch scripts/probe.sbatch [CONFIG]
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/probe_difficulty.py --config "${1:-configs/stage0_512_A.yaml}" --n 48
