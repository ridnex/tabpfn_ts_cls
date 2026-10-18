#!/bin/bash
#SBATCH --job-name=enc-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# --time is set at submit. Always --resume: a killed job continues from last.pt.
# Usage: sbatch --time=08:00:00 scripts/encoder_train.sbatch configs/enc_P0.yaml
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
test -f runs/enc_smoke/PASSED
echo "=== node: $(hostname)  config: $1"
"$PY" -m tsfm.encoder_train --config "$1" --resume
