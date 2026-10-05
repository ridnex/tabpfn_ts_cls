#!/bin/bash
#SBATCH --job-name=s0-datasweep
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Data check at several (sep_mult, noise_mult) settings. Args: pairs "sep,noise".
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
for pair in "$@"; do
    s="${pair%,*}"; n="${pair#*,}"
    "$PY" scripts/data_check.py --config configs/stage0_512_A.yaml --n 32 \
        --sep "$s" --noise "$n" --out "results/data_check_s${s}_n${n}"
done
