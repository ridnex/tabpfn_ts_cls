#!/bin/bash
#SBATCH --job-name=fc-p12
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# PhysioNet 2012 forecasting (t-PatchGNN protocol), one method per job.
# Usage: sbatch --job-name=fc-stage0 scripts/forecast.sbatch stage0 ["extra forecast_p12.py flags"]
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh  # picks the V100 env
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
"$PY" scripts/forecast_p12.py --method "$1" --n-jobs "${SLURM_CPUS_PER_TASK:-8}" ${2:-}
