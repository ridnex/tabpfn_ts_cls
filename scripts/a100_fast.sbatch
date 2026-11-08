#!/bin/bash
#SBATCH --job-name=a100-fast
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=gpu203-02-r
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=00:45:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# A100 TIMING ONLY (accuracy = V100), fast setting K=256 x 8 members x 1 estimator: per-stage profiles
# (s1 / s2 / s3 / dec / outside, wall = total inference fit + predict) on P19 split 1 + Taxi (8 members).
# RUNS = "tag=ckpt_dir ..." ("teacher" ckpt = TabPFN-3).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
RUNS=${RUNS:-"teacher=teacher v4p1=distill_v4 v5b_p1=distill_v5b v5b_p3=distill_v5bp3 v6b_p1=distill_v6b v6b_p3=distill_v6bp3"}
# SPLITS = P19 splits to profile (default "1"); PYR=1 also profiles Taxi
SPLITS=${SPLITS:-1}; PYR=${PYR:-1}
DATASETS=${DATASETS:-P19}
PROF=(--datasets "$DATASETS" --pyr Taxi --pyr-members 8 --k 256 --members 8 --estimators 1)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); echo "GPU: $GPU"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'" || { echo "broken GPU node $(hostname)"; exit 1; }
for tr in $RUNS; do
  tag=${tr%%=*}; r=${tr#*=}
  STU=(); [ "$r" != teacher ] && STU=(--student "runs/$r/best.ckpt")
  for sp in $SPLITS; do "$PY" scripts/profile_stages.py --exps full --split "$sp" "${PROF[@]}" "${STU[@]}"; done
  if [ "$PYR" = 1 ]; then "$PY" scripts/profile_stages.py --exps pyr "${PROF[@]}" "${STU[@]}"; fi
done
