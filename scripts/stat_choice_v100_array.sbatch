#!/bin/bash
#SBATCH --job-name=stat-choice-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --array=0-13
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Appendix Experiment 1: remove one / add one statistic. Ours 256-8-1, P12 / P19 / PAM, 5 Raindrop splits,
# normal setup, seeds 0/1/2 (--iv-seed). Task = one stat set (scripts/stat_choice.py):
#   0 all | 1-7 no<stat> | 8-13 plus<q10|median|q90|dmean|dmaxabs|dstd>
# Seed 0 of "all" and "no<stat>" already exists in results/raindrop_{p12,p19,pam}.csv
# (interval_k256_m8e1_gpu_set{all,no<stat>}_v100) -> those tasks run seeds 1,2 only. 510 runs in total.
# -> results/stat_choice/<set>.csv (own file per task; done runs are skipped on resubmit)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
SETS=(all nomean nostd nomin nomax nolast noslope nocount plusq10 plusmedian plusq90 plusdmean plusdmaxabs plusdstd)
i=$SLURM_ARRAY_TASK_ID; SET=${SETS[$i]}
if [ $i -le 7 ]; then SEEDS=1,2; else SEEDS=0,1,2; fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  set $SET seeds $SEEDS"
"$PY" scripts/stat_choice.py --set $SET --seeds $SEEDS; rc=$?
echo "===== done rc=$rc ($(date -u +%T))"; exit $rc
