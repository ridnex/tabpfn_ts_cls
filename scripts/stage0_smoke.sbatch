#!/bin/bash
#SBATCH --job-name=stage0-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Preflight for both sizes: checks, Phase A with stop+resume, short Phase B.
# Exits non-zero on any failure; writes runs/stage0_smoke/PASSED on success.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
rm -rf runs/stage0_smoke runs/stage0_smoke_*
for W in 512 1024; do
    echo "===== $W columns"
    "$PY" scripts/stage0_checks.py "configs/stage0_${W}_A.yaml"
    "$PY" -m tsfm.stage0_train --config "configs/stage0_smoke_${W}_A.yaml" --stop-at 25
    "$PY" -m tsfm.stage0_train --config "configs/stage0_smoke_${W}_A.yaml" --resume
    "$PY" -m tsfm.stage0_train --config "configs/stage0_smoke_${W}_B.yaml"
    test -f "runs/stage0_smoke_${W}_B/best.pt"
done
mkdir -p runs/stage0_smoke && touch runs/stage0_smoke/PASSED
echo "===== smoke PASSED"
