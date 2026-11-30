#!/bin/bash
#SBATCH --job-name=prep-icu
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# sbatch scripts/prep_icu.sbatch scripts/prep_mimic4.py  (or scripts/prep_eicu.py). Aggregates only.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "===== $1 ($(date -u +%T))"
"$PY" "$1"
echo "===== done ($(date -u +%T))"
