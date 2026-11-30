#!/bin/bash
#SBATCH --job-name=profile-test-rows-big-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# TabPFN-3 test-row parallelism: predict_proba time for 1 / 10 / 100 / 1000 / all test rows,
# P12 only, up to 100k test rows (real test rows repeated past 1199), our 256-8-1 table, 1st member, 1 estimator, default fit_mode, split 1.
# -> results/profile_test_rows_big.{csv,png}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
PYTHONPATH=src "$PY" scripts/profile_test_rows.py --datasets P12 --sizes 1,100,1000,10000,30000,100000 --tag big
echo "===== done ($(date -u +%T))"
