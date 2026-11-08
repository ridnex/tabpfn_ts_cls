#!/bin/bash
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# P19, one member with K questions (default 4096) instead of 8 members x 512:
#   1. per-operation timing profile, split 1 (scripts/profile_ops.py --passes ops)
#   2. accuracy + total time, 5 splits (scripts/eval_raindrop.py), tag $TAG
# GPU / time / CPUs come from sbatch flags. Env: K, TAG, CK (student ckpt, empty = teacher).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
K=${K:-4096}
CK=${CK:-}
TAG=${TAG:?set TAG}
STU=()
[ -n "$CK" ] && STU=(--student "$CK")
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  K=$K TAG=$TAG CK=${CK:-teacher}"
"$PY" scripts/profile_ops.py --datasets P19 --k "$K" --passes ops "${STU[@]}"
for s in 1 2 3 4 5; do
  "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split $s --tag "$TAG" \
    --iv-k "$K" --iv-members 1 "${STU[@]}"
done
