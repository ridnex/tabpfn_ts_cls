#!/bin/bash
#SBATCH --job-name=sample-unishape-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --array=0-14
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Small-train test for frozen UniShape + TabPFN-3, same subsets as ours (scripts/eval_sample.py --method unishape).
# task i: dataset = i / 5 (P12, P19, PAM), split = i % 5 + 1. Shares 1/5/10/25/50 % x 3 draws + 100 % once.
# Embeddings computed once per dataset (first task, file lock) -> results/fm_emb/{ds}_unishape.npy. -> results/sample_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM); DS=${DSS[$((i / 5))]}; S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  unishape $DS split $S"
PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/eval_sample.py --dataset $DS --split $S --method unishape \
  --fracs 0.01,0.05,0.1,0.25,0.5,1 || { echo "FAILED unishape $DS split $S"; exit 1; }
echo "===== done ($(date -u +%T))"
