#!/bin/bash
#SBATCH --job-name=prep-mimic3-kedgn
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# MIMIC-III exactly as KEDGN / DBGL: mimic3-benchmarks (YerevaNN, ea0314c) in-hospital-mortality + split_train_val,
# then scripts/prep_mimic3_kedgn.py (medical_ts_datasets reader logic) -> data/mimic3/mimic3_kedgn.npz.
# The benchmark needs plain .csv: the tables it reads are decompressed outside the project. Aggregates only.
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
RAW=/ibex/user/zharkyy/data/physionet/physionet.org/files/mimiciii/1.4
CSV=/ibex/user/zharkyy/data/physionet/mimiciii_csv
BM=/ibex/user/zharkyy/data/physionet/mimic3_benchmark
SRC=/ibex/user/zharkyy/third_party_src/mimic3-benchmarks
mkdir -p "$CSV" "$BM"
for t in PATIENTS ADMISSIONS ICUSTAYS D_ICD_DIAGNOSES DIAGNOSES_ICD CHARTEVENTS LABEVENTS OUTPUTEVENTS; do
  [ -s "$CSV/$t.csv" ] || { echo "unzip $t ($(date -u +%T))"; zcat "$RAW/$t.csv.gz" > "$CSV/$t.csv.part" && mv "$CSV/$t.csv.part" "$CSV/$t.csv"; }
done
cd "$SRC"
step() { echo "===== $* ($(date -u +%T))"; "$PY" -m "$@"; }
[ -d "$BM/root" ] || step mimic3benchmark.scripts.extract_subjects "$CSV" "$BM/root" \
    -i mimic3benchmark/resources/itemid_to_variable_map.csv
step mimic3benchmark.scripts.validate_events "$BM/root"
step mimic3benchmark.scripts.extract_episodes_from_subjects "$BM/root"
step mimic3benchmark.scripts.split_train_and_test "$BM/root"
step mimic3benchmark.scripts.create_in_hospital_mortality "$BM/root" "$BM/in-hospital-mortality"
step mimic3models.split_train_val "$BM/in-hospital-mortality"
cd "$PROJ"
echo "===== prep_mimic3_kedgn ($(date -u +%T))"
"$PY" scripts/prep_mimic3_kedgn.py "$BM/in-hospital-mortality"
echo "===== done ($(date -u +%T))"
