#!/bin/bash
#SBATCH --job-name=dist-data
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job 2 (data smoke). GPU and time at submit (see scripts/submit_distill.sh):
#   sbatch --gres=gpu:v100:1 --time=01:00:00 scripts/distill_check.sbatch --data
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
"$PY" scripts/distill_checks.py "$@"
