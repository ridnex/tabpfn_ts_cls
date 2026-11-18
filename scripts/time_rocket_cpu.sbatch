#!/bin/bash
#SBATCH --job-name=rocket-cpu-time
#SBATCH --partition=batch
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# CPU-only feature time, RocketPFN 1 group: filled (aeon) vs no filling (masked, torch on CPU), P12 / P19.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/time_rocket_cpu.py --datasets P12 P19
