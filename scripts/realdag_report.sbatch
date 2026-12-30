#!/bin/bash
#SBATCH --job-name=realdag-report
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Merge the CSV parts and write results/realdag_report.md (submit with --dependency=afterany:<jobs>).
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
/ibex/user/zharkyy/conda-environments/tabpfn-v100/bin/python scripts/realdag_report.py
