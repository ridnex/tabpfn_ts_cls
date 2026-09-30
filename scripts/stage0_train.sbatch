#!/bin/bash
#SBATCH --job-name=stage0-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# --time is set at submit. Always --resume: a killed job continues from last.pt.
# Usage: sbatch --time=06:00:00 scripts/stage0_train.sbatch configs/stage0_512_A.yaml
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
test -f runs/stage0_smoke/PASSED
echo "=== node: $(hostname)  config: $1"
"$PY" -m tsfm.stage0_train --config "$1" --resume
