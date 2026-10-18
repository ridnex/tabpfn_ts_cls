#!/bin/bash
#SBATCH --job-name=plasticc
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=05:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# PLAsTiCC (train -> DDF test chunk): prep, ours (interval K=512), RocketPFN no-norm.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTHONPATH=src
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
[ -f data/plasticc/plasticc_ddf.npz ] || "$PY" scripts/eval_plasticc.py --prep || exit 1
echo "===== interval  ($(date -u +%F' '%H:%M:%S) UTC)"
"$PY" scripts/eval_plasticc.py --method interval --n-jobs 6
echo "===== rocketpfn no-norm  ($(date -u +%F' '%H:%M:%S) UTC)"
"$PY" scripts/eval_plasticc.py --method rocketpfn --rocket-no-norm --n-jobs 6
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
