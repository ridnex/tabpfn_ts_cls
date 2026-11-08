#!/bin/bash
#SBATCH --job-name=prof-fast
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Per-stage timing in the fast setting: P19 split 1 (all train / test rows), K=256 x 8 members x 1
# estimator, teacher + v6b Phase 1 / 2 / 3. Rows -> results/profile_stages.csv (exp full, notes estimators=1).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
A=(--exps full --datasets P19 --k 256 --members 8 --estimators 1)
"$PY" scripts/profile_stages.py "${A[@]}"
for r in distill_v6b distill_v6bp2 distill_v6bp3; do
  "$PY" scripts/profile_stages.py "${A[@]}" --student runs/$r/best.ckpt
done
