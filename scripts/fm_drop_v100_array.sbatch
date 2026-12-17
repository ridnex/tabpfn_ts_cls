#!/bin/bash
#SBATCH --job-name=fm-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Hidden-sensor test (0, 10..50 %) of frozen MOMENT / MantisV2 embeddings + TabPFN-3 / LogReg (scripts/eval_fm.py --drop),
# 5 splits; task = (dataset, fm). MIMIC3 / EICU: embeddings computed first (scripts/fm_embed.py) if missing.
# -> results/raindrop_{ds}.csv, fm_{fm}_{tabpfn|logreg}_v100_{drop0|rdropNN}
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM P12 P19 PAM MIMIC3 EICU MIMIC3 EICU); FM=(mantis mantis mantis moment moment moment mantis mantis moment moment)
i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} ${FM[$i]}"
if [ ! -f "results/fm_emb/${DS[$i]}_${FM[$i]}.npy" ]; then
  PYTHONPATH="$PROJ/third_party_fm:$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_embed.py --dataset "${DS[$i]}" --fm "${FM[$i]}" || { echo "FAILED embed"; exit 1; }
fi
PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/eval_fm.py --dataset "${DS[$i]}" --fm "${FM[$i]}" --drop --tag _v100 || { echo "FAILED eval"; exit 1; }
echo "===== done ($(date -u +%T))"
