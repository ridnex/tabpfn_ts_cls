#!/bin/bash
#SBATCH --job-name=dist-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job 6 (full distillation). Always --resume: a killed job continues from last.pt.
#   sbatch --time=26:00:00 scripts/distill_train.sbatch configs/distill_s2.yaml
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
# REQUIRE_SMOKE=0: started in parallel with the smoke (a killer job cancels this one if it fails)
if [ "${REQUIRE_SMOKE:-1}" = 1 ]; then
  test -f "runs/${SMOKE_RUN:-distill_smoke}/PASSED" || { echo "distill smoke not passed"; exit 1; }
fi
test -f runs/distill_data_smoke/PASSED || { echo "data smoke not passed"; exit 1; }
NAME=$(grep -m1 '^name:' "$1" | awk '{print $2}')
mkdir -p "runs/$NAME" && rm -f "runs/$NAME/FAILED"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  node: $(hostname)  config: $1"
"$PY" -m tsfm.distill --config "$1" --resume
rc=$?
[ $rc -eq 0 ] || echo "exit $rc" > "runs/$NAME/FAILED"
exit $rc
