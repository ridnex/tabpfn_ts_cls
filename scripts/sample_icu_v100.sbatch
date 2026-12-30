#!/bin/bash
#SBATCH --job-name=sample-icu-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-29
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Small-train test on MIMIC3 / EICU, same subsets for every method (scripts/subsets.py), test full.
# task i: method = i / 10 (0 ours 256-8-1 eval_prior.py, 1 rocketpfn no-fill g1, 2 unishape + TabPFN-3 eval_sample.py),
# dataset = (i % 10) / 5 (MIMIC3, EICU), split = i % 5 + 1. Shares 1/5/10/25/50 % x 3 draws + 100 % once (check).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
export PYTHONPATH="$PROJ/src:$PROJ/scripts:$PYTHONPATH"
i=$SLURM_ARRAY_TASK_ID
DSS=(MIMIC3 EICU); DS=${DSS[$(( (i % 10) / 5 ))]}; S=$(( i % 5 + 1 )); B=$((i / 10)); F=0.01,0.05,0.1,0.25,0.5,1
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  block $B $DS split $S"
if [ $B -eq 0 ]; then
  "$PY" scripts/eval_prior.py --exp small --dataset $DS --split $S --fracs $F --models tabpfn3 || { echo "FAILED ours $DS $S"; exit 1; }
else
  M=$([ $B -eq 1 ] && echo rocketpfn || echo unishape)
  "$PY" scripts/eval_sample.py --dataset $DS --split $S --method $M --fracs $F || { echo "FAILED $M $DS $S"; exit 1; }
fi
echo "===== done ($(date -u +%T))"
