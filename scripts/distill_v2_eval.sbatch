#!/bin/bash
#SBATCH --job-name=dist2-eval
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job C: v2 student (runs/distill_v2/best.ckpt, lowest val KL) on Raindrop P12 / P19 / PAM,
# 5 splits, interval K512 x 8 members, tag v2_student (teacher on V100: tag v100final_teacher),
# then per-stage timing on P19 (teacher timing from the v2 smoke job).
# TAXI=1: also PYRREGULAR Taxi (8 members) + Taxi per-stage timing (1 member).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
CK=${CK:-runs/distill_v2/best.ckpt}
TAG=${TAG:-v2_student}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ckpt: $CK"
for s in 1 2 3 4 5; do
  "$PY" scripts/eval_raindrop_p12.py --method interval --split $s --tag "$TAG" --student "$CK"
  "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split $s --tag "$TAG" --student "$CK"
  "$PY" scripts/eval_raindrop.py --dataset PAM --method interval --split $s --tag "$TAG" --student "$CK"
done
"$PY" scripts/profile_stages.py --exps rows --rows 10000,all --student "$CK"
if [ "${TAXI:-0}" = 1 ]; then
  "$PY" scripts/eval_pyr.py --method interval --dataset Taxi --tag "$TAG" --student "$CK"
  "$PY" scripts/profile_stages.py --exps pyr --pyr Taxi --pyr-members 1 --student "$CK"
fi
