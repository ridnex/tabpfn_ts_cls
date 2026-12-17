#!/bin/bash
#SBATCH --job-name=ists-full-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --array=0-7
# ISTS-PLM full training (authors' 20 epochs, measured), splits 2-5 x P12/P19, one per task -> results/plm_timing.csv
set -uo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1; unset PYTHONPATH
DSS=(P12 P19); DS=${DSS[$((SLURM_ARRAY_TASK_ID / 4))]}; SPLIT=$((SLURM_ARRAY_TASK_ID % 4 + 2))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $SPLIT"
cd /ibex/user/zharkyy/third_party_src/ISTS_run
mkdir -p save/s$SPLIT logs/s$SPLIT
/ibex/user/zharkyy/conda-environments/ists-plm/bin/python /ibex/user/zharkyy/tabpfn_ts_cls/scripts/ists_time.py $DS --full --split=$SPLIT || { echo "FAILED $DS $SPLIT"; exit 1; }
echo "===== done"
