#!/bin/bash
#SBATCH --job-name=realdag-label
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Real DAG test, Part C: the label is a DAG node. 20 DAGs x (official roots, D1 on P12, D1 on PAM).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
"$PY" scripts/eval_realdag.py --mode label
rc=$?; echo "===== exit $rc ($(date -u +%T))"; exit $rc
