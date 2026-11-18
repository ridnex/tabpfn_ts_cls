#!/bin/bash
#SBATCH --job-name=rocket-masked-time
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# RocketPFN 1 group feature time on a V100 node: filled aeon CPU vs no-filling numba CPU vs no-filling GPU.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  CPU: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
"$PY" scripts/time_rocket_masked.py P12 P19
