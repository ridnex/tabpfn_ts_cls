#!/bin/bash
#SBATCH --job-name=pyr-three
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# One PYRREGULAR dataset, three methods: ours (interval K=512), RocketPFN no-norm, flat TabPFN.
# Rows go to the usual results/pyr/{interval,rocketpfn_nonorm,flat}.csv (timings included).
# Usage: sbatch --job-name=pyr-insect scripts/pyr_three.sbatch InsectWingbeat
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
NJ="${SLURM_CPUS_PER_TASK:-6}"
for M in "interval" "rocketpfn --rocket-no-norm --tag nonorm" "flat"; do
    echo "===== $1 $M  ($(date -u +%F' '%H:%M:%S) UTC)"
    "$PY" scripts/eval_pyr.py --dataset "$1" --method $M --n-jobs "$NJ"
done
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
