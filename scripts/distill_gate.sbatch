#!/bin/bash
#SBATCH --job-name=dist-gate
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Job 5 (probe gate): starts ~150 min after the training job starts (see submit_distill.sh),
# waits for runs/<run>/probe.ckpt, evaluates P12 + P19 split 1; reports only (no --enforce).
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY"
"$PY" scripts/distill_gate.py --run "${RUN:-distill_s2}" --cancel "${CANCEL:-}" --train-job "${TRAIN_JOB:-}" ${GATE_ARGS:-}
