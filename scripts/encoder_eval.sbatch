#!/bin/bash
#SBATCH --job-name=enc-eval
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# UCR 92 x 30 for an encoder run. Resumes per dataset.
# Usage: sbatch scripts/encoder_eval.sbatch enc_P2 [n_estimators]
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
RUN="$1"
N="${2:-1}"
OUT="results/ucr_${RUN}$([ "$N" = 1 ] || echo "_e$N")"
for R in $(seq 0 29); do
    echo "===== resample $R  ($(date -u +%H:%M:%S) UTC)"
    "$PY" scripts/eval_ucr.py --ckpt "runs/${RUN}/best.pt" --tag "${RUN}_e${N}" --n-estimators "$N" \
        --resample "$R" --out "$OUT/resample_$(printf %02d "$R").csv"
done
"$PY" scripts/stage0_report.py "$OUT"
