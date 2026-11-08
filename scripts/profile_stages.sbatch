#!/bin/bash
#SBATCH --job-name=prof-stages
#SBATCH --account=pi-kalnisp
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Per-stage TabPFN-3 timing (V100). Extra args go to scripts/profile_stages.py:
#   sbatch scripts/profile_stages.sbatch
#   sbatch --time=00:20:00 --job-name=prof-smoke scripts/profile_stages.sbatch --exps rows --rows 2000
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY  CPUs: ${SLURM_CPUS_PER_TASK}"
"$PY" scripts/profile_stages.py "$@"
echo "===== exit $? ($(date -u +%F' '%H:%M:%S) UTC)"
