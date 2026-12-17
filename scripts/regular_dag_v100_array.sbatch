#!/bin/bash
#SBATCH --job-name=regdag-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# DAG / column-structure tests on regular data (scripts/eval_regular_dag.py): rotation, non-linear mix,
# paired columns (+ width / noise controls); TabPFN-3 (ours) vs XGBoost vs LogReg.
# Array: 0-4 = UCR (10 datasets) resample 0-4, 5-9 = UEA (5 datasets) resample 0-4. -> results/regular_dag.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
SUITES=(ucr uea); SU=${SUITES[$((i / 5))]}
R=$(( i % 5 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $SU resample $R"
"$PY" scripts/eval_regular_dag.py --suite $SU --resample $R
echo "===== done ($(date -u +%T))"
