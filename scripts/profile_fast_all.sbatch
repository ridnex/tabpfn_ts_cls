#!/bin/bash
#SBATCH --job-name=prof-fast
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Per-stage timing, fast setting K=256 x 8 members x 1 estimator (V100).
# EXPS=full -> P19 split 1; EXPS=pyr -> Taxi. RUNS = space-separated run dirs ("teacher" = TabPFN-3).
#   sbatch --export=ALL,EXPS=pyr,RUNS="teacher distill_v4" scripts/profile_fast_all.sbatch
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
A=(--exps "$EXPS" --datasets P19 --pyr Taxi --pyr-members 8 --k 256 --members 8 --estimators 1)
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  exps: $EXPS  runs: $RUNS"
for r in $RUNS; do
  if [ "$r" = teacher ]; then "$PY" scripts/profile_stages.py "${A[@]}"
  else "$PY" scripts/profile_stages.py "${A[@]}" --student "runs/$r/best.ckpt"; fi
done
