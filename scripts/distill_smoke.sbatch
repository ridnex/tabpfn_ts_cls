#!/bin/bash
#SBATCH --job-name=dist-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job 3 (distill smoke): 100 steps, stop, resume to 200, then verify -> runs/distill_smoke/PASSED
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
rm -rf runs/distill_smoke
"$PY" -m tsfm.distill --config configs/distill_smoke.yaml --stop-at 100
"$PY" -m tsfm.distill --config configs/distill_smoke.yaml --resume
"$PY" scripts/distill_checks.py --train-verify --run distill_smoke
