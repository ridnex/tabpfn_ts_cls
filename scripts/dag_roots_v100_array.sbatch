#!/bin/bash
#SBATCH --job-name=dag-roots-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Naive TS -> random DAG -> table -> TabPFN-3 (scripts/eval_dag.py). Task = dataset (P12 / P19 / PAM),
# 5 Raindrop splits, static included. Per member: 5 DAGs x 500 nodes, ROOTS 50 and 100 root cells each (value + mask,
# missing = -10), 50 random output nodes each -> 250 cols (+static); 5 members averaged; rows for m1 and m5.
# -> results/dag_raindrop.csv (accuracy, AUROC/AUPRC or F1, load / dag / tabpfn / end-to-end time)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); ds=${DS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for R in 50 100; do for s in 1 2 3 4 5; do
  echo "===== $ds split $s roots $R ($(date -u +%T))"
  "$PY" scripts/eval_dag.py --dataset $ds --split $s --roots $R --dags 5 --nodes 500 --feats 50 --members 5 \
    --tag v100 || exit 1
done; done
echo "===== all done ($(date -u +%T))"
