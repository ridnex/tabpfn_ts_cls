#!/bin/bash
#SBATCH --job-name=repo-check-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# 1) new repo irregular-ts-tabpfn: ours 256-8-1 + flat TabPFN, P12/P19/PAM, 5 splits (check = old numbers, + PAM flat on A100)
# 2) old repo: RocketPFN 1 group no filling on PAM, A100 (missing cell)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
R=/ibex/user/zharkyy/irregular-ts-tabpfn
for s in 1 2 3 4 5; do
  for ds in P12 P19 PAM; do
    (cd $R && "$PY" scripts/run_raindrop.py --dataset $ds --split $s)
    (cd $R && "$PY" scripts/run_raindrop.py --dataset $ds --split $s --method flat)
  done
  (cd "$PROJ" && PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PAM --method rocketpfn --split $s \
      --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_a100)
done
echo "===== all done ($(date -u +%T))"
