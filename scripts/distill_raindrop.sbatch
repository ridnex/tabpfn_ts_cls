#!/bin/bash
#SBATCH --job-name=dist-raindrop
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=05:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job 7 (final): student best.ckpt on Raindrop P12 / P19 / PAM, 5 splits, interval K512 x 8,
# tag student_s2 in results/raindrop_*.csv; then full-workload stage timing (profile_stages).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
CK="runs/${RUN:-distill_s2}/best.ckpt"
test -f "$CK" || { echo "missing $CK"; exit 1; }
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  student: $CK"
for s in 1 2 3 4 5; do
  "$PY" scripts/eval_raindrop_p12.py --method interval --split $s --tag student_s2 --student "$CK"
  "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split $s --tag student_s2 --student "$CK"
  "$PY" scripts/eval_raindrop.py --dataset PAM --method interval --split $s --tag student_s2 --student "$CK"
done
"$PY" scripts/profile_stages.py --exps full --student "$CK"
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
