#!/bin/bash
#SBATCH --job-name=gsnf-check
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# GSNF (official code, reconstructed config) reproduction check on our setting, split 1 only:
# PhysioNet12 and P12, 50 epochs, A100. Compare with the paper (PN12 86.7/56.9, P12 87.5/56.3)
# before running all splits / P19. -> results/gsnf.csv (accuracy + per-epoch / train / test time)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
"$PY" scripts/run_gsnf.py --dataset PN12 --split 1 --tag check
"$PY" scripts/run_gsnf.py --dataset P12 --split 1 --tag check
echo "===== all done ($(date -u +%T))"
