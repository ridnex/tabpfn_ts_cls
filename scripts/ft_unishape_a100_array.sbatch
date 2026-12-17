#!/bin/bash
#SBATCH --job-name=ft-unishape-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --array=0-14
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Full fine-tuning of unishape (scripts/fm_ft.py): task = dataset (P12 / P19 / PAM) x split 1-5. Resubmitting resumes / skips done.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); i=$SLURM_ARRAY_TASK_ID; D=${DS[$((i/5))]}; s=$((i%5+1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  unishape $D split $s"
PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_ft.py --dataset $D --fm unishape --split $s --tag a100 || { echo "FAILED unishape $D split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
