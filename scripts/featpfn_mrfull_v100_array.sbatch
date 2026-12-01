#!/bin/bash
#SBATCH --job-name=featpfn-mrfull-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=24:00:00
#SBATCH --array=0-12
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Same flags / env as featpfn_mrfull_a100.sbatch: masked MultiRocket n_kernels=6250 (49,728 features), NO filling,
# NaN kept, TabPFN-3 fully default, static. One V100 per (dataset, split): P12 3-5 (1-2 exist on A100), P19 1-5,
# PAM 1-5. Tag ts2_mr_full_v100. Skips a (method, split) already in the CSV.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
JOBS=(P12:3 P12:4 P12:5 P19:1 P19:2 P19:3 P19:4 P19:5 PAM:1 PAM:2 PAM:3 PAM:4 PAM:5)
DS=${JOBS[$SLURM_ARRAY_TASK_ID]%%:*}; s=${JOBS[$SLURM_ARRAY_TASK_ID]##*:}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $s"
f=results/raindrop_${DS,,}.csv
if awk -F, -v s="$s" '$2=="ts2_mr_full_v100" && $3==s {f=1} END {exit !f}' "$f"; then echo "skip (exists)"; exit 0; fi
PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset $DS --split $s --method ts2_mr --mr-kernels 6250 --tag full_v100 \
  || { echo "FAILED $DS split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
