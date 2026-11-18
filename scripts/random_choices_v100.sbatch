#!/bin/bash
#SBATCH --job-name=rand-choices-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# New random choices for the interval questions. Ours 256-8-1, GPU features, TabPFN pure default,
# with static, P12 / P19 / PAM, 5 Raindrop splits, one V100 node. Tags *_rc_<variant>:
#   v0s0/v0s1/v0s2 : today's questions, question seeds 0 / 1 / 2 (noise level)
#   v1 : + time unit   (50% of questions: window in hours on the patient clock instead of slots)
#   v2 : + anchor      (50% of questions: window counted back from the last observation)
#   v3 : v1 + v2
# v1-v3 use seed 0 and keep the same sensor / window / stat draws as v0s0 (paired).
# P19 clock = slot + 1 h (hours ~ slots); PAM has no clock (hours = slots, so v1 = v0s0 there).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
BASE="--method interval --iv-gpu --iv-tabpfn-default --iv-k 256 --iv-members 8 --iv-estimators 1"
T=k256_m8e1_gpu_default_v100_rc
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  for V in "v0s0|--iv-seed 0" "v0s1|--iv-seed 1" "v0s2|--iv-seed 2" \
           "v1|--iv-hours-p 0.5" "v2|--iv-end-p 0.5" "v3|--iv-hours-p 0.5 --iv-end-p 0.5"; do
    name=${V%%|*}; opt=${V#*|}
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py $BASE $opt --split $s --tag ${T}_$name
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 $BASE $opt --split $s --tag ${T}_$name
    PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM $BASE $opt --split $s --tag ${T}_$name
  done
done
echo "===== all done ($(date -u +%T))"
