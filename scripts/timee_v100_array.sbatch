#!/bin/bash
#SBATCH --job-name=timee-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TimEE zero-shot (end-to-end in-context TSC), 5 Raindrop splits, no static; task = (dataset, missing mode):
#   raw = NaN kept (TimEE's own handling), fill = forward fill. One split per process (time = load + predict).
# Exact mask-free attention (scripts/eval_timee.py --check). -> results/raindrop_{ds}.csv, timee_{raw,fill}_v100
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export HF_HOME=/ibex/user/zharkyy/hf_home HF_HUB_OFFLINE=1
DS=(P12 P19 PAM P12 P19 PAM); MODE=(raw raw raw fill fill fill)
i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} ${MODE[$i]}"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH="$PROJ/third_party_timee:$PROJ/src:$PROJ/scripts" "$PY" scripts/eval_timee.py --dataset "${DS[$i]}" \
    --mode "${MODE[$i]}" --splits $s --tag _v100 || exit 1
done
echo "===== done ($(date -u +%T))"
