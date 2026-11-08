#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# One PYRREGULAR dataset, one model (teacher, or student with CK=...):
#   1. per-operation profile (scripts/profile_ops.py, 1 member), passes $PASSES
#   2. EVAL=1: accuracy, interval K512 x 8 members (scripts/eval_pyr.py), tag $TAG
# GPU / time come from sbatch flags. Env: DS (dataset), TAG, CK (student ckpt, empty = teacher),
# PASSES (default ops,kernels,prep), EVAL (default 1).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=${DS:-InsectWingbeat}
CK=${CK:-}
TAG=${TAG:?set TAG}
STU=()
[ -n "$CK" ] && STU=(--student "$CK")
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  DS=$DS TAG=$TAG CK=${CK:-teacher}"
"$PY" scripts/profile_ops.py --datasets "$DS" --passes "${PASSES:-ops,kernels,prep}" "${STU[@]}"
if [ "${EVAL:-1}" = 1 ]; then
  "$PY" scripts/eval_pyr.py --method interval --dataset "$DS" --tag "$TAG" "${STU[@]}"
fi
