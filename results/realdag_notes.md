**Where the official code differs from the task description (I followed the code)**

- In `mlp.py` the first linear layer is not a possible column. The columns come from the layers after it. So "layer 1" here = the first hidden layer right after the roots, and every column is at least one more layer away from the roots.
- `mlp.py` uses one activation (Tanh, Identity or ReLU) for the whole DAG, because `model_configs.py` sets `mix_activations = False`. The config saved inside the v1 checkpoint has `True`, and also some other ranges. I used `model_configs.py`, as you asked.
- `prior_mlp_scale_weights_sqrt` and `random_feature_rotation` are not in `model_configs.py`. I took `True` for both from the checkpoint config.
- The hidden size is at least 2 x columns + 1 in the official code, so it is at least 513 here.
- With block-wise dropout, a layer-1 node sees only one block of neighbouring roots, already in D1. Because of the root order, this is a block of neighbouring sensors / times.
- With `in_clique`, the official code can put the label node among the columns. In the label check such a DAG is redrawn.

**Choices in Part A**

- First-layer weights are divided by sqrt(roots / 12), counting values and flags as roots. The bias is not changed (PyTorch default, as in the official code).
- D2 uses the same seed, graph and weights as D1. The random subset is taken from the values that the node already sees in D1 (they differ only with block-wise dropout). Weights are multiplied by sqrt(values seen in D1 / values kept). Only layer 1 is selected: after the next layers a column can still reach most roots (see section 5).
- If D1 or D2 of a member is not finite on train, both move to seed + 8, so that they stay paired. Constant = no change on train beyond float32 rounding.
- DAG columns are standardized with train statistics before the models, because raw values can be extremely large or small. This does not remove information.
- R0: columns that are never measured in train are dropped. No time averaging was needed: R0 fits in 32 GB on all three datasets.
- Z-scored values are not clipped (`eval_dag.py` clips to +-5, `eval_flatdag.py` does not).

**Choices in Part B**

- Scattered slots: slope and last use the true time of the slots. When a window covers the whole record, scattered = interval.
- Mixing: node = activation(sum of weight x parent), no bias, 2 or 3 parents. B2 and B4 use the same mixing graph for the same seed.
- B1 uses today's default shortest window of 3 steps. The older run in `flatdag_raindrop.csv` used 9 steps on PAM, so PAM B1 can differ from it.

**Choices in the label check**

- One table per DAG, no static columns. The 2,000 patients are drawn again for every DAG. Scaling uses only the 1,000 train rows.
- A DAG is redrawn if the label is almost constant (fewer than 50 rows in one class) or is also a column. This never happened.
- DAGs with an unpredictable label are kept in the planned result (both models are near 50 there).

**Models**

- The random seed is reset before every fit and predict, because TabPFN-3 predictions depend on the global random state. Old results did not do this, so they can differ a little.
- With 1 estimator, TabPFN-3 adds SVD columns to the table by default. XGBoost does not get them. This was left as it is.
- XGBoost: 100 trees, depth 5, learning rate 0.1, on CPU, as in `eval_rotate.py`. PAM uses the same settings with 8 classes.

**Checks before the run (V100 smoke job 58767007): all passed**

1. My generator = official `mlp.py`: 60 of 60 outputs bit-identical, on CPU and on GPU.
2. Shuffling patients only shuffles rows, and changed test patients change nothing for train rows (P12, P19, PAM, all tables).
3. Scattered and interval nodes use the same sensor, statistic and number of slots. No table contains the label.
4. DAG numbers are logged (section 5).
5. Every table and both models ran on small P12 and PAM subsets, and with 1 member at full size on all datasets.

**Problems**

No job failed, nothing was resubmitted, and no DAG had to be redrawn. Things to keep in mind when reading the numbers:

- **Label check, half of the DAGs cannot show anything.** In 10 of 20 DAGs the official label node has no input (see section 2). I noticed this only after the run. I kept the planned result as the main one and did not draw new DAGs. In the other 10 DAGs with official roots both models are near 100, so there is little room for a difference there too.
- **The gap on R0 is not only about the DAG.** R0 has 1,735 to 1,737 (P12), about 2,000 (P19) and 10,200 (PAM) columns, the DAG tables have at most 256 + static. So "gap on D1 minus gap on R0" also contains the effect of fewer columns. There is no control table with 256 columns and no DAG structure made from the same raw points (for example random linear mixes), so this test cannot separate the two.
- **A bigger gap does not mean that the DAG table is better.** On PAM both models are much worse on D1 and D2 than on R0; XGBoost just loses more. On P19 TabPFN is better on D1 than on R0, XGBoost is about the same in AUROC and worse in AUPRC. See section 3.
- With 8 members the DAG tables average 8 models and R0 is one model. The 1-member rows are the fairer comparison with R0.
- There are only 8 DAGs, the same 8 for all splits, and the 5 splits share patients. So the std over splits is too small to describe the full uncertainty.
- D2 changes layer 1 only. Columns of D2 still reach almost as many roots as columns of D1, because later layers mix everything again (section 5).
- TabPFN-3 on R0 used up to 31.1 of 32 GB on P19, close to the limit.
- B1 agrees with the older TabITS run on this grid (`flatdag_raindrop.csv`, TabPFN, mean of 5 splits): P12 87.9 / 58.5 and P19 90.3 / 58.7 (AUROC / AUPRC) in both, PAM 97.8 / 98.1 now and 97.9 / 98.1 before (accuracy / F1).
- The report job (58768057) ran on its own. I ran the report script again afterwards by hand to add this text and the extra table in section 2. Jobs: main 58768055, label check 58768056, smoke 58767007.
