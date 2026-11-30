#!/bin/bash
#SBATCH --job-name=fm-embed
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Frozen FM embeddings, once per dataset: task = (dataset, fm) in P12/P19/PAM x mantis/moment.
# -> results/fm_emb/{ds}_{fm}.npy. Then run scripts/eval_fm_v100.sbatch.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM P12 P19 PAM); FM=(mantis mantis mantis moment moment moment)
i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} ${FM[$i]}"
PYTHONPATH="$PROJ/third_party_fm:$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_embed.py --dataset "${DS[$i]}" --fm "${FM[$i]}" || exit 1
echo "===== done ($(date -u +%T))"
