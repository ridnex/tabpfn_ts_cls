#!/bin/bash
#SBATCH --job-name=prep-ivpvae
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MIMIC-IV (task 0) and eICU (task 1) exactly as IVP-VAE / GSNF (arXiv 2605.10179), then -> npz.
#   MIMIC-IV: scripts/ivpvae_mimic4.py on MIMIC-IV v3.1 (IVP-VAE used v1.0, not accessible: counts differ)
#   eICU:     scripts/ivpvae_eicu.py on eICU v2.0 (same version)
# Work dirs (patient-level intermediate files) outside the project. Aggregates only.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
W=/ibex/user/zharkyy/data/physionet/ivpvae_work
case $SLURM_ARRAY_TASK_ID in
  0) "$PY" -W ignore scripts/ivpvae_mimic4.py $W/mimic4 /ibex/user/zharkyy/data/physionet/physionet.org/files/mimiciv/3.1
     "$PY" scripts/prep_ivpvae.py mimic4 $W/mimic4/data/mimic4/processed/mimic4_full_dataset.csv \
       $W/mimic4/data/mimic4/processed/mortality_labels.csv ;;
  1) "$PY" -W ignore scripts/ivpvae_eicu.py $W/eicu
     "$PY" scripts/prep_ivpvae.py eicu $W/eicu/processed/eicu_data.csv $W/eicu/processed/eicu_labels.csv ;;
esac
echo "===== done ($(date -u +%T))"
