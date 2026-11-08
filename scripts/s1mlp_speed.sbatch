#!/bin/bash
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Speed check of the attention-free Stage 1 (untrained, random weights; timing only, no accuracy):
# per-operation timing (scripts/profile_ops.py --passes ops, 1 member, P19 split 1 + Taxi) for
# runs/s1mlp_speed/d<depth>.ckpt (scripts/make_s1mlp_ckpt.py). Compare with the teacher rows of
# results/profile_ops.csv. GPU / time / CPUs come from sbatch flags. Env: DEPTHS (default 0,1,3).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  DEPTHS=${DEPTHS:-0,1,3}"
for d in $(echo "${DEPTHS:-0,1,3}" | tr , ' '); do
  "$PY" scripts/profile_ops.py --datasets P19,Taxi --passes ops --student "runs/s1mlp_speed/d$d.ckpt"
done
