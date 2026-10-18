#!/bin/bash
#SBATCH --job-name=stage0-eval
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# One job, all 30 resamples in a loop (each ~1-3 min). Resumes per dataset.
# Usage: sbatch scripts/stage0_eval.sbatch 512 [n_estimators] [phase A|B] [extra eval_ucr flags]
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
W="$1"
N="${2:-1}"
PH="${3:-B}"
EXTRA="${4:-}"
OUT="results/ucr_stage0_${W}$([ "$PH" = B ] || echo "_phase$PH")$([ "$N" = 1 ] || echo "_e$N")"
# RS="0 1 2" env var: run only these resamples (split over jobs); report only on a full run.
for R in ${RS:-$(seq 0 29)}; do
    echo "===== resample $R  ($(date -u +%H:%M:%S) UTC)"
    "$PY" scripts/eval_ucr.py --ckpt "runs/stage0_${W}_${PH}/best.pt" --tag "stage0_${W}_${PH}_e${N}" --n-estimators "$N" $EXTRA \
        --resample "$R" --out "$OUT/resample_$(printf %02d "$R").csv"
done
[ -n "${RS:-}" ] || "$PY" scripts/stage0_report.py "$OUT"
