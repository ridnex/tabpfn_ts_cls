#!/bin/bash
#SBATCH --job-name=time-rd
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Clean timing, all datasets x methods on one GPU. GPU type and time come from the command line:
#   sbatch --job-name=time-v100 --gres=gpu:v100:1 --time=14:00:00 scripts/time_raindrop.sbatch
# Extra args go to time_raindrop.py, e.g. --datasets P12,P19 --methods interval_k512_m8e8,interval_k256_m8e1
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY  CPUs: ${SLURM_CPUS_PER_TASK}"
"$PY" scripts/time_raindrop.py --repeats 3 --n-jobs "${SLURM_CPUS_PER_TASK:-6}" "$@"
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
