#!/bin/bash
#SBATCH --job-name=prep-mimic3
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# MIMIC-III 48 h in-hospital mortality -> data/mimic3/mimic3_ihm.npz (scripts/prep_mimic3.py, aggregates only)
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
"$PY" scripts/prep_mimic3.py
