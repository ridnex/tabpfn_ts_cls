#!/bin/bash
#SBATCH --job-name=fm-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# FM end to end on A100; task = (dataset, fm) in P12/P19/PAM x mantis/moment.
# 1) embeddings, once per dataset (timed: weights load + embed -> results/fm_emb/{ds}_{fm}_time.json)
# 2) TabPFN-3 / logreg, one split per process (as our runs), total_time = load + embed + table + classifier
# -> results/raindrop_{ds}.csv, method fm_{fm}_{clf}_a100
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM P12 P19 PAM); FM=(mantis mantis mantis moment moment moment)
i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} ${FM[$i]}"
PYTHONPATH="$PROJ/third_party_fm:$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_embed.py --dataset "${DS[$i]}" --fm "${FM[$i]}" || exit 1
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/eval_fm.py --dataset "${DS[$i]}" --fm "${FM[$i]}" \
    --splits $s --tag _a100 --e2e || exit 1
done
echo "===== done ($(date -u +%T))"
