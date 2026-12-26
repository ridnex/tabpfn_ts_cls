#!/bin/bash
#SBATCH --job-name=sample1-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-59
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Small-train test at 1 % of train (stratified, 3 draws, same subsets for all methods; scripts/subsets.py), test full.
# task i: block = i / 15 -> 0 ours 256-8-1 (eval_prior.py), 1 RocketPFN no filling, 2 Mantis + TabPFN-3 (eval_sample.py),
#         3 MTM with validation cut by the same share (8:1, mtm_sample.py --val-sub);
#         dataset = (i % 15) / 5 (P12, P19, PAM), split = i % 5 + 1.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM); B=$((i / 15)); DS=${DSS[$(( (i % 15) / 5 ))]}; S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  block $B $DS split $S"
export PYTHONPATH="$PROJ/src:$PROJ/scripts:${PYTHONPATH:-}"
case $B in
  0) "$PY" scripts/eval_prior.py --exp small --dataset $DS --split $S --fracs 0.01 --models tabpfn3 ;;
  1) "$PY" scripts/eval_sample.py --dataset $DS --split $S --method rocketpfn --fracs 0.01 ;;
  2) "$PY" scripts/eval_sample.py --dataset $DS --split $S --method mantis --fracs 0.01 ;;
  3) "$PY" scripts/mtm_sample.py --dataset $DS --split $S --frac 0.01 --val-sub ;;
esac || { echo "FAILED block $B $DS split $S"; exit 1; }
echo "===== done ($(date -u +%T))"
