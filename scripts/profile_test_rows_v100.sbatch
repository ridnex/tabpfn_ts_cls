#!/bin/bash
#SBATCH --job-name=profile-test-rows-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TabPFN-3 test-row parallelism: predict_proba time for 1 / 10 / 100 / 1000 / all test rows,
# our 256-8-1 table (static included), first member's classifier, 1 estimator, default fit_mode, split 1, P12 + P19.
# -> results/profile_test_rows.{csv,png}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
PYTHONPATH=src "$PY" scripts/profile_test_rows.py
echo "===== done ($(date -u +%T))"
