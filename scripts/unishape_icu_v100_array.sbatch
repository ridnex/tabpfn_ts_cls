#!/bin/bash
#SBATCH --job-name=unishape-icu-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Frozen UniShape + TabPFN-3 / LogReg, hidden-sensor test (0, 10..50 %), MIMIC3 / EICU, 5 splits (scripts/fm_frozen_new.py).
# -> results/raindrop_{ds}.csv, unishape_{tabpfn|lr}_v100_{drop0|rdropNN}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(MIMIC3 EICU); i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} unishape"
rc=0
for s in 1 2 3 4 5; do
  PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_frozen_new.py --dataset ${DS[$i]} --fm unishape --split $s --tag v100 --clfs tabpfn,lr || { echo "FAILED ${DS[$i]} split $s"; rc=1; }
done
echo "===== all done ($(date -u +%T))"; exit $rc
