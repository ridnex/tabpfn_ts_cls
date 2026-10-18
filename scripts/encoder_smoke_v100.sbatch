#!/bin/bash
#SBATCH --job-name=enc-smoke-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# V100 preflight (fp16 + grad scaler): checks, 40-step P0 (stop/resume), P1, P2.
# Writes runs/enc_smoke_v100/PASSED; does not touch the A100 smoke marker.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "PY=$PY"
rm -rf runs/enc_smoke_v100 runs/enc_smoke_P0 runs/enc_smoke_P1 runs/enc_smoke_P2
"$PY" scripts/encoder_checks.py configs/enc_P0.yaml configs/enc_P2.yaml
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P0.yaml --stop-at 25
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P0.yaml --resume
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P1.yaml
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P2.yaml
test -f runs/enc_smoke_P2/best.pt
mkdir -p runs/enc_smoke_v100 && touch runs/enc_smoke_v100/PASSED
echo "===== V100 smoke PASSED"
