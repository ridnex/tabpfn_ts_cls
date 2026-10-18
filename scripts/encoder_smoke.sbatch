#!/bin/bash
#SBATCH --job-name=enc-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Preflight: checks, then 40-step P0 (stop at 25 + resume), P1, P2.
# Exits non-zero on any failure; writes runs/enc_smoke/PASSED on success.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
rm -rf runs/enc_smoke runs/enc_smoke_*
"$PY" scripts/encoder_checks.py configs/enc_P0.yaml configs/enc_P2.yaml
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P0.yaml --stop-at 25
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P0.yaml --resume
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P1.yaml
"$PY" -m tsfm.encoder_train --config configs/enc_smoke_P2.yaml
test -f runs/enc_smoke_P2/best.pt
mkdir -p runs/enc_smoke && touch runs/enc_smoke/PASSED
echo "===== smoke PASSED"
