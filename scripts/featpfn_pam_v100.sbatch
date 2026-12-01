#!/bin/bash
#SBATCH --job-name=featpfn-pam-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Same flags / env as featpfn_a100.sbatch (NO filling, NaN kept, TabPFN-3 fully default, static), PAM, 5 Raindrop
# splits, one V100. Tags ts2_c22_v100, masht_v100 -> results/raindrop_pam.csv. Skips (method, split) already in the CSV.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
has() { awk -F, -v m="$2" -v s="$3" '$2==m && $3==s {f=1} END {exit !f}' "results/raindrop_$1.csv"; }
for s in 1 2 3 4 5; do
  for M in ts2_c22 masht; do
    if has pam ${M}_v100 $s; then echo "skip PAM ${M}_v100 split $s (exists)"; continue; fi
    echo "===== PAM $M split $s ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset PAM --split $s --method $M --tag v100 || echo "FAILED PAM $M split $s"
  done
done
echo "===== all done ($(date -u +%T))"
