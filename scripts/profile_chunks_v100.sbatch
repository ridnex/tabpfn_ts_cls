#!/bin/bash
#SBATCH --job-name=profile-chunks-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Data size or chunk loop? P12 split 1, predict time for 10k test rows with TabPFN-3 row chunk
# = default (2048, mem auto) / none / 2048 / 512 (memory_saving off). Our 256-8-1 table, 1st member, 1 estimator.
# -> results/profile_chunks.{csv,png}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
PYTHONPATH=src "$PY" scripts/profile_chunks.py --sizes 10000
echo "===== done ($(date -u +%T))"
