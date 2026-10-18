#!/bin/bash
#SBATCH --job-name=pyr-eval
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=4-00:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# All 34 PYRREGULAR datasets for one method, cheapest first. Each dataset runs in its
# own process (an OOM kills only that dataset) with a per-dataset time limit.
# Resumes: datasets already "ok" in results/pyr/<method>.csv are skipped.
# Usage: sbatch --job-name=pyr-flat scripts/pyr_eval.sbatch flat ["Dataset1 Dataset2"] ["extra eval_pyr.py flags"]
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
mkdir -p results/pyr
# V100 (sm_70) needs the cu126 torch build; A100 keeps the default env.
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q V100; then
    PY=/ibex/user/zharkyy/conda-environments/tabpfn-v100/bin/python
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
M="$1"
DATASETS="${2:-DodgerLoopDay DodgerLoopGame DodgerLoopWeekend PickupGestureWiimoteZ ShakeGestureWiimoteZ
Garment Animals JapaneseVowels GestureMidAirD1 GestureMidAirD2 GestureMidAirD3 GesturePebbleZ1
GesturePebbleZ2 MelbournePedestrian AllGestureWiimoteX AllGestureWiimoteY AllGestureWiimoteZ
Mimic3 Pamap2 Vehicles Seabirds CharacterTrajectories AsphaltObstaclesCoordinates PLAID Ldfpa Abf
AsphaltRegularityCoordinates AsphaltPavementTypeCoordinates SpokenArabicDigits Physionet2012
GeolifeSupervised Physionet2019 InsectWingbeat Taxi}"
for D in $DATASETS; do
    echo "===== $D  ($(date -u +%F' '%H:%M:%S) UTC)"
    timeout 16h "$PY" scripts/eval_pyr.py --method "$M" --dataset "$D" --n-jobs "${SLURM_CPUS_PER_TASK:-8}" ${3:-}
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "[exit $rc] $D (timeout/OOM/crash)"
        echo "$(date -u +%FT%T),$D,$M,failed_exit_$rc" >> "results/pyr/${M}_crashes.csv"
    fi
done
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
