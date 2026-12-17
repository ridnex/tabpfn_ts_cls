#!/bin/bash
#SBATCH --job-name=ft-mantis-icu-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Full fine-tuning of mantis (scripts/fm_ft.py): task = dataset (MIMIC3 / EICU) x split 1-5. Resubmitting resumes / skips done.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(MIMIC3 EICU); i=$SLURM_ARRAY_TASK_ID; D=${DS[$((i/5))]}; s=$((i%5+1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  mantis $D split $s"
PYTHONPATH="$PROJ/third_party_fm:$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_ft.py --dataset $D --fm mantis --split $s --tag v100 || { echo "FAILED mantis $D split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
