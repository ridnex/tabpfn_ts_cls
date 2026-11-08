#!/bin/bash
#SBATCH --job-name=fast-eval
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Fast setting: interval K=256 x 8 members x 1 estimator, tag ${TAG}_fast.
# P12 / P19 / PAM (5 splits) + Taxi. CK unset = TabPFN-3 teacher. DS="PAM TAXI" limits datasets.
#   sbatch --export=ALL,CK=runs/distill_v5b/best.ckpt,TAG=v5b_p1 scripts/fast_eval.sbatch
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=${DS:-"P12 P19 PAM TAXI"}
FAST=(--iv-k 256 --iv-members 8 --iv-estimators 1)
STU=(); [ -n "${CK:-}" ] && STU=(--student "$CK")
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ckpt: ${CK:-teacher}  tag: ${TAG}_fast  ds: $DS"
for s in 1 2 3 4 5; do
  [[ $DS == *P12* ]] && "$PY" scripts/eval_raindrop_p12.py --method interval --split $s --tag "${TAG}_fast" "${STU[@]}" "${FAST[@]}"
  [[ $DS == *P19* ]] && "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split $s --tag "${TAG}_fast" "${STU[@]}" "${FAST[@]}"
  [[ $DS == *PAM* ]] && "$PY" scripts/eval_raindrop.py --dataset PAM --method interval --split $s --tag "${TAG}_fast" "${STU[@]}" "${FAST[@]}"
done
[[ $DS == *TAXI* ]] && "$PY" scripts/eval_pyr.py --method interval --dataset Taxi --tag "${TAG}_fast" "${STU[@]}" "${FAST[@]}"
true
