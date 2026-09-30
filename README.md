# TabPFN-3 for time-series classification

## Parallel temporal experiment

The new experiment keeps internal preprocessing, circular-shift grouping,
Stage 1 and Stage 3. It sends `[CLS, H, Z]` to Stage 2. `H` is unchanged;
`Z` comes from a 64-channel branch with parallel kernel-3 convolutions at
dilations 1, 2, 4, 8. Temporal tokens reuse their original token's RoPE position.
Each Stage-2 block has a temporal-key attention-logit bias initialized to -12.
Fixed RoPE frequencies stay frozen in both phases.

`configs/parallel_A.yaml` trains only branch/gates for 5,000 steps at 1e-4.
`configs/parallel_B.yaml` starts from A's synthetic-best checkpoint and trains
branch/gates at 5e-5 and Stage 2 at 1e-5 for 20,000 steps.
The generator mixture is 50% shapes/signals/CNN labeler, 50% position/amplitude/
frequency/phase/interval/mean/variance/slope tasks. There is no outer classifier
preprocessing, column shuffling, feature subsampling, or augmentation.

```bash
sbatch scripts/parallel_smoke.sbatch
# Submit full training only after runs/parallel_smoke/PASSED exists.
sbatch scripts/parallel_train.sbatch configs/parallel_A.yaml
# Phase B must depend on successful completion of Phase A.
sbatch --dependency=afterok:A_JOB_ID scripts/parallel_train.sbatch configs/parallel_B.yaml
sbatch --dependency=afterok:B_JOB_ID --array=0-29%6 scripts/parallel_eval.sbatch B
python scripts/parallel_report.py
```

Training resumes from `last.pt` with optimizer, scheduler, and RNG states.
Checkpoint selection uses only 256 fixed synthetic tasks every 500 steps.
Training fails immediately on nonfinite losses/gradients or unexpected frozen
gradients. Preflight checks include disabled/masked pretrained equivalence,
position alignment, phase freezing, and full-size memory checks. The 200-step
smoke run also checks checkpoint loading, optimizer/RNG restore, and inference.

Evaluation uses the same 92 datasets and resamples 0–29, one estimator, and no
target-dataset optimization. Separate CSVs record runtime, failures and gates.
Only Phase B is evaluated on UCR; Phase A evaluation and a new baseline run
were cancelled. The existing baseline results source still needs to be chosen.
Failed entries are retried on rerun. The report averages within dataset before
averaging datasets; paired differences use shared successful resamples and
include their counts. Missing results are explicit in `summary.json`.

## Earlier serial experiment

Add **Stage 1b** (windowed time attention, window 32, RoPE) between TabPFN-3's
Stage 1 and Stage 2, then finetune on synthetic TS data. Still in-context
learning at test time: one forward pass, no training on the target dataset.

## Layout
```
src/tsfm/model/stage1b.py   Stage 1b (local attention + MLP, zero-init output = identity at start)
src/tsfm/model/tspfn.py     TabPFNV3TS (subclass of tabpfn v3), loaders, TSPFNClassifier
src/tsfm/data/              generators: shapes, signals, labeler; sampler (on the fly, GPU)
src/tsfm/train.py           finetuning loop (PFN loss)
configs/                    debug / phaseA / phaseB
scripts/                    env.sh, sanity.py, *.sbatch
```

## Run
```bash
sbatch scripts/sanity.sbatch                       # equivalence, grads, generators, memory
sbatch scripts/train.sbatch configs/debug.yaml     # 200-step smoke run
sbatch scripts/train.sbatch configs/phaseA.yaml    # Stage 1b only, 5k steps, lr 1e-4
sbatch scripts/train.sbatch configs/phaseB.yaml    # everything, 20k steps, lr 1e-5
```
Outputs: `runs/<name>/{train_log.csv,val_log.csv,best.pt,last.pt}`.
`best.pt` = lowest loss on a fixed synthetic validation set (never UCR).

## Use a finetuned model
```python
from tsfm.model.tspfn import load_finetuned, TSPFNClassifier
clf = TSPFNClassifier(load_finetuned("runs/phaseB/best.pt")).fit(X_train, y_train)
y_hat = clf.predict(X_test)   # X: (n, length) raw series; no ensemble, no shuffling
```
