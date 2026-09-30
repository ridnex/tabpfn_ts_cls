#!/bin/bash
#SBATCH --job-name=parallel-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/parallel_checks.py
"$PY" -m tsfm.parallel_train --config configs/parallel_smoke.yaml --resume
"$PY" scripts/parallel_checks.py --checkpoint runs/parallel_smoke/last.pt
