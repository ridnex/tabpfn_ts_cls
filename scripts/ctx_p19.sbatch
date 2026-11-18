#!/bin/bash
#SBATCH --job-name=ctx-p19
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Context-size test: does the v5b gap on P19 shrink with fewer train rows (P12 has 9.6k)?
# Teacher vs v5b Phase 2, P19 train subsampled to 3k / 10k / all (stratified, seed 0), 5 Raindrop splits,
# same setting as the old v5b numbers (256-8-1, CPU features, all_features, static). Tag ctx<n>_<model>_fast.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
FAST=(--iv-k 256 --iv-members 8 --iv-estimators 1)
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for n in 3000 10000 0; do
  for m in teacher v5b_p2; do
    STU=(); [ "$m" = v5b_p2 ] && STU=(--student runs/distill_v5bp2/best.ckpt)
    tag="ctx$([ $n = 0 ] && echo all || echo $n)_${m}"
    for s in 1 2 3 4 5; do
      "$PY" scripts/eval_raindrop.py --dataset P19 --method interval --split $s --tag "${tag}_fast" \
        --max-train $n "${STU[@]}" "${FAST[@]}"
    done
  done
done
true
