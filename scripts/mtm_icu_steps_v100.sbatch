#!/bin/bash
#SBATCH --job-name=mtm-icu-steps-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-49
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM small-train on MIMIC3 / EICU: train + val cut by the same share (8:1), test full, same step budget as 100 %
# (scripts/mtm_sample.py --val-sub --step-budget). The 3 draws run IN PARALLEL on the one GPU.
# task i: dataset = i / 25 (MIMIC3, EICU), split = (i % 25) / 5 + 1, frac = (0.01 0.05 0.1 0.25 0.5)[i % 5].
# 100 % = earlier mtm_v100_drop0 rows. -> results/sample_raindrop.csv (method mtm_val81_steps)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(MIMIC3 EICU); FR=(0.01 0.05 0.1 0.25 0.5)
DS=${DSS[$((i / 25))]}; S=$(( (i % 25) / 5 + 1 )); F=${FR[$((i % 5))]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  MTM $DS split $S frac $F"
rc=0; pids=()
for D in 0 1 2; do
  "$PY" scripts/mtm_sample.py --dataset $DS --split $S --frac $F --draw $D --val-sub --step-budget > "logs/mtm-icu-steps-${SLURM_ARRAY_JOB_ID}_${i}_d$D.out" 2>&1 &
  pids+=($!)
done
for k in 0 1 2; do wait ${pids[$k]} || { echo "FAILED $DS split $S frac $F draw $k"; rc=1; }; done
grep -h "^\[ok\]" logs/mtm-icu-steps-${SLURM_ARRAY_JOB_ID}_${i}_d*.out
echo "===== done ($(date -u +%T))"; exit $rc
