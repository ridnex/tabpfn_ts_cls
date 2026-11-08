#!/bin/bash
#SBATCH --job-name=taxi-sub
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Context-size test: Taxi train subsampled to 3k / 10k / 30k rows (stratified, seed 0; full test set),
# fast setting K256 x 8 members x 1 estimator, teacher vs v5b Phase 1. Full 85k = *_fast runs.
# Gap shrinking at small n => students fail to extrapolate to long contexts.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
FAST=(--iv-k 256 --iv-members 8 --iv-estimators 1)
for n in 3000 10000 30000; do
  "$PY" scripts/eval_pyr.py --method interval --dataset Taxi --max-train $n --tag "teacher_fast_n$n" "${FAST[@]}"
  "$PY" scripts/eval_pyr.py --method interval --dataset Taxi --max-train $n --tag "v5b_p1_fast_n$n" \
    --student runs/distill_v5b/best.ckpt "${FAST[@]}"
done
