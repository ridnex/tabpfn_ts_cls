# Real DAG test: does a DAG table help TabPFN more than XGBoost?

Made 2026-12-29 20:54 UTC by scripts/realdag_report.py. All numbers in points (x100).

**Label check (can the test see a DAG effect at all?)**

- official random roots: TabPFN does NOT clearly win (+0.42 AUROC points, 95% interval -0.23 to +1.09)
- D1 on P12: TabPFN clearly wins (+1.29 AUROC points, 95% interval +0.28 to +2.25)
- D1 on PAM: TabPFN does NOT clearly win (+0.98 AUROC points, 95% interval -0.35 to +2.25)

## 1. Status

- Parts A and B: 210 of 210 results finished (3 datasets x 5 splits x 7 tables x 2 models).
- Label check: 120 of 120 fits finished.
- Missing in Parts A and B: nothing.

## 2. Label check

The label is a node of the DAG (split at its train median, official noise on). 1,000 train and 1,000 test rows, one table per DAG.

| Roots | DAGs | TabPFN AUROC | XGBoost AUROC | TabPFN - XGBoost | 95% bootstrap interval | TabPFN better in |
|---|---|---|---|---|---|---|
| official random roots | 20 | 74.9 ± 25.5 | 74.5 ± 25.7 | +0.42 | [-0.23, +1.09] | 16 of 20 |
| D1 on P12 | 20 | 67.5 ± 18.0 | 66.2 ± 16.9 | +1.29 | [+0.28, +2.25] | 13 of 20 |
| D1 on PAM | 20 | 66.0 ± 17.2 | 65.0 ± 14.8 | +0.98 | [-0.35, +2.25] | 14 of 20 |

Extra, not in the plan (added after seeing the results, so weaker evidence). In 10 of the 20 DAGs the official label node has no input at all: block-wise dropout leaves the last node outside every block and `y_is_effect` picks this node. Its label is pure noise, so no model can win there. The same results, split by whether the label node has any path from the roots (this uses the graph only, not the scores):

| Roots | Label node | DAGs | TabPFN AUROC | XGBoost AUROC | TabPFN - XGBoost | 95% bootstrap interval | TabPFN better in |
|---|---|---|---|---|---|---|---|
| official random roots | connected | 10 | 99.7 ± 0.6 | 99.5 ± 0.8 | +0.25 | [+0.13, +0.39] | 10 of 10 |
| official random roots | no input (noise) | 10 | 50.1 ± 2.1 | 49.5 ± 2.7 | +0.60 | [-0.68, +1.90] | 6 of 10 |
| D1 on P12 | connected | 10 | 84.7 ± 5.5 | 82.2 ± 5.3 | +2.43 | [+1.45, +3.36] | 8 of 10 |
| D1 on P12 | no input (noise) | 10 | 50.4 ± 1.8 | 50.2 ± 1.3 | +0.15 | [-1.24, +1.56] | 5 of 10 |
| D1 on PAM | connected | 10 | 81.9 ± 7.2 | 78.8 ± 6.1 | +3.11 | [+2.30, +4.12] | 10 of 10 |
| D1 on PAM | no input (noise) | 10 | 50.0 ± 2.2 | 51.2 ± 1.8 | -1.15 | [-2.80, +0.41] | 4 of 10 |

## 3. Results

Mean ± std over 5 splits. R0 is one table; the others average 8 members.

### P12

| Table | AUROC TabPFN | AUROC XGBoost | AUROC TabPFN - XGBoost | AUPRC TabPFN | AUPRC XGBoost | AUPRC TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | 83.6 ± 1.1 | 84.7 ± 2.1 | -1.1 ± 1.7 | 47.2 ± 3.5 | 49.6 ± 3.5 | -2.5 ± 2.9 |
| D1 DAG, original | 82.9 ± 2.3 | 82.7 ± 2.2 | +0.2 ± 0.8 | 45.2 ± 3.7 | 45.3 ± 2.8 | -0.0 ± 2.2 |
| D2 DAG, layer-1 selection | 83.3 ± 1.6 | 83.0 ± 1.8 | +0.3 ± 0.2 | 46.4 ± 3.6 | 46.0 ± 3.8 | +0.3 ± 0.7 |
| B1 interval | 87.9 ± 1.2 | 88.1 ± 1.3 | -0.2 ± 0.4 | 58.5 ± 4.4 | 59.5 ± 2.8 | -1.0 ± 1.9 |
| B2 interval + mixing | 87.4 ± 1.1 | 87.8 ± 1.4 | -0.5 ± 0.3 | 57.3 ± 3.0 | 58.2 ± 3.1 | -1.0 ± 0.8 |
| B3 scattered | 88.1 ± 1.2 | 88.2 ± 1.2 | -0.1 ± 0.2 | 58.9 ± 3.0 | 58.5 ± 2.5 | +0.3 ± 0.7 |
| B4 scattered + mixing | 87.5 ± 1.2 | 88.0 ± 1.1 | -0.5 ± 0.5 | 56.7 ± 2.2 | 57.6 ± 1.7 | -0.9 ± 1.0 |

### P19

| Table | AUROC TabPFN | AUROC XGBoost | AUROC TabPFN - XGBoost | AUPRC TabPFN | AUPRC XGBoost | AUPRC TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | 82.7 ± 2.6 | 86.1 ± 2.1 | -3.4 ± 1.9 | 43.4 ± 3.8 | 51.0 ± 3.3 | -7.7 ± 2.7 |
| D1 DAG, original | 85.8 ± 2.0 | 85.9 ± 2.0 | -0.1 ± 0.8 | 48.4 ± 4.0 | 47.3 ± 3.3 | +1.0 ± 1.2 |
| D2 DAG, layer-1 selection | 85.7 ± 2.3 | 85.0 ± 1.8 | +0.7 ± 0.7 | 47.3 ± 3.9 | 46.8 ± 3.7 | +0.5 ± 0.5 |
| B1 interval | 90.3 ± 2.5 | 90.6 ± 2.2 | -0.3 ± 0.6 | 58.7 ± 5.0 | 60.8 ± 3.8 | -2.1 ± 1.6 |
| B2 interval + mixing | 89.7 ± 2.3 | 90.5 ± 2.4 | -0.8 ± 0.7 | 57.0 ± 4.5 | 59.8 ± 3.6 | -2.9 ± 1.1 |
| B3 scattered | 89.7 ± 2.5 | 90.3 ± 2.4 | -0.7 ± 0.5 | 57.2 ± 5.1 | 59.2 ± 3.8 | -2.1 ± 1.4 |
| B4 scattered + mixing | 89.2 ± 2.4 | 90.2 ± 2.4 | -1.0 ± 0.6 | 55.4 ± 4.6 | 58.2 ± 3.9 | -2.8 ± 1.0 |

### PAM

| Table | Accuracy TabPFN | Accuracy XGBoost | Accuracy TabPFN - XGBoost | Macro F1 TabPFN | Macro F1 XGBoost | Macro F1 TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | 94.8 ± 0.5 | 86.2 ± 2.0 | +8.6 ± 2.1 | 95.4 ± 0.6 | 85.9 ± 2.0 | +9.5 ± 2.5 |
| D1 DAG, original | 80.9 ± 1.9 | 68.4 ± 1.1 | +12.5 ± 1.6 | 83.3 ± 1.6 | 69.1 ± 1.2 | +14.1 ± 1.7 |
| D2 DAG, layer-1 selection | 80.2 ± 0.9 | 69.4 ± 2.4 | +10.8 ± 1.9 | 82.5 ± 0.5 | 70.2 ± 2.0 | +12.3 ± 2.0 |
| B1 interval | 97.8 ± 0.4 | 96.9 ± 0.5 | +1.0 ± 0.2 | 98.1 ± 0.3 | 97.3 ± 0.4 | +0.8 ± 0.2 |
| B2 interval + mixing | 97.7 ± 0.5 | 96.5 ± 0.6 | +1.2 ± 0.3 | 98.0 ± 0.3 | 97.0 ± 0.4 | +1.0 ± 0.3 |
| B3 scattered | 98.7 ± 0.4 | 97.0 ± 1.0 | +1.8 ± 0.7 | 98.8 ± 0.4 | 97.3 ± 1.0 | +1.5 ± 0.7 |
| B4 scattered + mixing | 98.5 ± 0.3 | 97.0 ± 0.8 | +1.6 ± 0.6 | 98.7 ± 0.3 | 97.4 ± 0.7 | +1.3 ± 0.5 |

## 4. Paired differences per split

"Positive" = number of splits above 0. The last column only compares the mean with the std of the 5 differences: "within noise" means |mean| <= std. It is not a significance test.

### Does the DAG table change the gap? (gap = TabPFN - XGBoost)

| Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|
| gap D1 - gap R0, 8 members | P12 | AUROC | +2.5 | +2.0 | -0.9 | +2.0 | +0.7 | +1.3 ± 1.4 | 4 of 5 | within noise |
| gap D1 - gap R0, 8 members | P12 | AUPRC | -1.5 | +6.8 | +3.1 | +6.2 | -2.5 | +2.4 ± 4.3 | 3 of 5 | within noise |
| gap D1 - gap R0, 8 members | P19 | AUROC | +1.7 | +3.9 | +5.6 | +5.3 | +0.2 | +3.3 ± 2.3 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 8 members | P19 | AUPRC | +11.2 | +9.6 | +11.8 | +7.2 | +3.7 | +8.7 ± 3.3 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 8 members | PAM | Accuracy | +4.7 | +3.0 | +0.7 | +2.2 | +9.0 | +3.9 ± 3.2 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 8 members | PAM | Macro F1 | +4.6 | +5.4 | +0.5 | +2.7 | +9.9 | +4.6 ± 3.5 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 1 member | P12 | AUROC | +5.4 | +3.7 | -0.3 | +4.4 | +2.8 | +3.2 ± 2.2 | 4 of 5 | larger than the std |
| gap D1 - gap R0, 1 member | P12 | AUPRC | +3.3 | +11.6 | +4.5 | +8.4 | +0.5 | +5.7 ± 4.4 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 1 member | P19 | AUROC | +0.9 | +5.4 | +6.3 | +6.3 | +2.5 | +4.3 ± 2.5 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 1 member | P19 | AUPRC | +8.5 | +8.8 | +10.2 | +8.2 | +5.5 | +8.3 ± 1.7 | 5 of 5 | larger than the std |
| gap D1 - gap R0, 1 member | PAM | Accuracy | +2.8 | -0.0 | -0.6 | +2.6 | +5.4 | +2.1 ± 2.4 | 3 of 5 | within noise |
| gap D1 - gap R0, 1 member | PAM | Macro F1 | +2.2 | +0.2 | -1.7 | +2.1 | +5.7 | +1.7 ± 2.8 | 4 of 5 | within noise |
| gap D2 - gap R0, 8 members | P12 | AUROC | +3.9 | +1.1 | -0.5 | +1.5 | +0.9 | +1.4 ± 1.6 | 4 of 5 | within noise |
| gap D2 - gap R0, 8 members | P12 | AUPRC | +1.4 | +5.6 | +3.5 | +3.9 | -0.5 | +2.8 ± 2.4 | 4 of 5 | larger than the std |
| gap D2 - gap R0, 8 members | P19 | AUROC | +3.4 | +4.7 | +5.7 | +5.5 | +1.4 | +4.1 ± 1.8 | 5 of 5 | larger than the std |
| gap D2 - gap R0, 8 members | P19 | AUPRC | +9.4 | +8.6 | +11.0 | +6.7 | +5.0 | +8.1 ± 2.4 | 5 of 5 | larger than the std |
| gap D2 - gap R0, 8 members | PAM | Accuracy | +3.9 | -1.7 | +1.1 | +3.6 | +4.1 | +2.2 ± 2.5 | 4 of 5 | within noise |
| gap D2 - gap R0, 8 members | PAM | Macro F1 | +3.5 | -0.2 | +1.4 | +4.3 | +4.8 | +2.7 ± 2.1 | 4 of 5 | larger than the std |
| gap D2 - gap R0, 1 member | P12 | AUROC | +4.3 | +4.1 | +0.6 | +4.3 | +0.9 | +2.9 ± 1.9 | 5 of 5 | larger than the std |
| gap D2 - gap R0, 1 member | P12 | AUPRC | +2.5 | +12.4 | +3.6 | +9.2 | +0.5 | +5.6 ± 5.0 | 5 of 5 | larger than the std |
| gap D2 - gap R0, 1 member | P19 | AUROC | +2.1 | +5.5 | +9.0 | +5.6 | -1.1 | +4.2 ± 3.9 | 4 of 5 | larger than the std |
| gap D2 - gap R0, 1 member | P19 | AUPRC | +8.4 | +11.3 | +12.3 | +6.0 | +6.0 | +8.8 ± 3.0 | 5 of 5 | larger than the std |
| gap D2 - gap R0, 1 member | PAM | Accuracy | +5.2 | +2.8 | +1.9 | -1.7 | +4.1 | +2.5 ± 2.7 | 4 of 5 | within noise |
| gap D2 - gap R0, 1 member | PAM | Macro F1 | +5.0 | +3.7 | +1.9 | -0.4 | +6.1 | +3.2 ± 2.6 | 4 of 5 | larger than the std |

### Does layer-1 selection help? (D2 - D1)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | D2 - D1 | P12 | AUROC | +0.3 | -0.7 | +0.9 | +0.0 | +1.6 | +0.4 ± 0.9 | 4 of 5 | within noise |
| TabPFN | D2 - D1 | P12 | AUPRC | +0.5 | +1.3 | +0.7 | -0.6 | +3.9 | +1.2 ± 1.7 | 4 of 5 | within noise |
| TabPFN | D2 - D1 | P19 | AUROC | +0.4 | -0.1 | -1.3 | -0.2 | +0.9 | -0.0 ± 0.8 | 2 of 5 | within noise |
| TabPFN | D2 - D1 | P19 | AUPRC | -1.5 | -0.4 | -1.2 | -1.7 | -0.5 | -1.1 ± 0.6 | 0 of 5 | larger than the std |
| TabPFN | D2 - D1 | PAM | Accuracy | -1.5 | -1.7 | -0.4 | +0.9 | -0.9 | -0.7 ± 1.1 | 1 of 5 | within noise |
| TabPFN | D2 - D1 | PAM | Macro F1 | -1.8 | -1.3 | -0.7 | +1.1 | -1.1 | -0.7 ± 1.1 | 1 of 5 | within noise |
| XGBoost | D2 - D1 | P12 | AUROC | -1.1 | +0.3 | +0.5 | +0.5 | +1.4 | +0.3 ± 0.9 | 4 of 5 | within noise |
| XGBoost | D2 - D1 | P12 | AUPRC | -2.4 | +2.4 | +0.3 | +1.6 | +1.9 | +0.8 ± 1.9 | 4 of 5 | within noise |
| XGBoost | D2 - D1 | P19 | AUROC | -1.3 | -0.9 | -1.4 | -0.5 | -0.3 | -0.9 ± 0.5 | 0 of 5 | larger than the std |
| XGBoost | D2 - D1 | P19 | AUPRC | +0.3 | +0.5 | -0.4 | -1.2 | -1.8 | -0.5 ± 1.0 | 2 of 5 | within noise |
| XGBoost | D2 - D1 | PAM | Accuracy | -0.7 | +3.0 | -0.7 | -0.4 | +3.9 | +1.0 ± 2.3 | 2 of 5 | within noise |
| XGBoost | D2 - D1 | PAM | Macro F1 | -0.7 | +4.3 | -1.6 | -0.5 | +4.1 | +1.1 ± 2.8 | 2 of 5 | within noise |

### Does mixing help? (B2 - B1, B4 - B3)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | B2 - B1 | P12 | AUROC | -0.5 | -0.8 | -0.4 | -0.3 | -0.7 | -0.6 ± 0.2 | 0 of 5 | larger than the std |
| TabPFN | B2 - B1 | P12 | AUPRC | +1.0 | -3.0 | -0.7 | -1.3 | -2.2 | -1.2 ± 1.5 | 1 of 5 | within noise |
| TabPFN | B2 - B1 | P19 | AUROC | -0.8 | -0.8 | -0.5 | -0.8 | -0.2 | -0.6 ± 0.3 | 0 of 5 | larger than the std |
| TabPFN | B2 - B1 | P19 | AUPRC | -2.5 | -1.7 | -2.1 | -2.0 | -0.4 | -1.7 ± 0.8 | 0 of 5 | larger than the std |
| TabPFN | B2 - B1 | PAM | Accuracy | -0.4 | -0.2 | +0.2 | -0.4 | +0.2 | -0.1 ± 0.3 | 2 of 5 | within noise |
| TabPFN | B2 - B1 | PAM | Macro F1 | -0.3 | -0.1 | +0.2 | -0.3 | +0.1 | -0.1 ± 0.2 | 2 of 5 | within noise |
| XGBoost | B2 - B1 | P12 | AUROC | -0.3 | +0.1 | -0.3 | -0.5 | -0.5 | -0.3 ± 0.3 | 1 of 5 | larger than the std |
| XGBoost | B2 - B1 | P12 | AUPRC | -1.0 | +0.0 | -0.7 | -2.4 | -2.1 | -1.2 ± 1.0 | 1 of 5 | larger than the std |
| XGBoost | B2 - B1 | P19 | AUROC | -0.1 | -0.0 | -0.9 | +0.2 | +0.2 | -0.1 ± 0.5 | 2 of 5 | within noise |
| XGBoost | B2 - B1 | P19 | AUPRC | -1.3 | -1.7 | -1.8 | +0.2 | -0.3 | -1.0 ± 0.9 | 1 of 5 | larger than the std |
| XGBoost | B2 - B1 | PAM | Accuracy | -0.6 | -0.2 | -0.4 | -0.6 | -0.2 | -0.4 ± 0.2 | 0 of 5 | larger than the std |
| XGBoost | B2 - B1 | PAM | Macro F1 | -0.5 | -0.2 | -0.1 | -0.4 | -0.2 | -0.3 ± 0.2 | 0 of 5 | larger than the std |
| TabPFN | B4 - B3 | P12 | AUROC | -0.6 | -0.8 | -0.9 | -0.2 | -0.6 | -0.6 ± 0.3 | 0 of 5 | larger than the std |
| TabPFN | B4 - B3 | P12 | AUPRC | -1.8 | -3.8 | -1.1 | -1.9 | -2.5 | -2.2 ± 1.0 | 0 of 5 | larger than the std |
| TabPFN | B4 - B3 | P19 | AUROC | -0.4 | -0.5 | -0.2 | -0.7 | -0.4 | -0.5 ± 0.2 | 0 of 5 | larger than the std |
| TabPFN | B4 - B3 | P19 | AUPRC | -2.8 | -0.9 | -2.1 | -2.5 | -0.6 | -1.8 ± 1.0 | 0 of 5 | larger than the std |
| TabPFN | B4 - B3 | PAM | Accuracy | -0.2 | +0.2 | -0.4 | -0.2 | -0.4 | -0.2 ± 0.2 | 1 of 5 | within noise |
| TabPFN | B4 - B3 | PAM | Macro F1 | -0.1 | +0.1 | -0.3 | -0.1 | -0.3 | -0.1 ± 0.2 | 1 of 5 | within noise |
| XGBoost | B4 - B3 | P12 | AUROC | -0.1 | -0.7 | -0.5 | -0.2 | +0.4 | -0.2 ± 0.4 | 1 of 5 | within noise |
| XGBoost | B4 - B3 | P12 | AUPRC | +0.0 | -2.6 | -1.4 | -0.5 | -0.4 | -0.9 ± 1.0 | 1 of 5 | within noise |
| XGBoost | B4 - B3 | P19 | AUROC | -0.6 | +0.5 | +0.5 | -0.1 | -0.8 | -0.1 ± 0.6 | 2 of 5 | within noise |
| XGBoost | B4 - B3 | P19 | AUPRC | -1.1 | -1.1 | -1.4 | -0.8 | -0.8 | -1.1 ± 0.3 | 0 of 5 | larger than the std |
| XGBoost | B4 - B3 | PAM | Accuracy | +0.0 | -0.4 | -0.4 | +0.6 | +0.2 | +0.0 ± 0.4 | 2 of 5 | within noise |
| XGBoost | B4 - B3 | PAM | Macro F1 | -0.0 | -0.3 | -0.2 | +0.5 | +0.3 | +0.1 ± 0.4 | 2 of 5 | within noise |

### Do neighbouring points matter? (B1 - B3, B2 - B4)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | B1 - B3 | P12 | AUROC | -0.3 | +0.3 | -0.5 | -0.7 | +0.3 | -0.2 ± 0.5 | 2 of 5 | within noise |
| TabPFN | B1 - B3 | P12 | AUPRC | -2.1 | +1.7 | -1.3 | -1.1 | +1.2 | -0.3 ± 1.6 | 2 of 5 | within noise |
| TabPFN | B1 - B3 | P19 | AUROC | +0.9 | +0.4 | +1.3 | +0.5 | +0.0 | +0.6 ± 0.5 | 5 of 5 | larger than the std |
| TabPFN | B1 - B3 | P19 | AUPRC | +1.8 | +1.8 | +3.1 | +0.9 | +0.2 | +1.5 ± 1.1 | 5 of 5 | larger than the std |
| TabPFN | B1 - B3 | PAM | Accuracy | -0.9 | +0.0 | -1.5 | -0.9 | -1.1 | -0.9 ± 0.6 | 0 of 5 | larger than the std |
| TabPFN | B1 - B3 | PAM | Macro F1 | -0.9 | -0.0 | -1.3 | -0.8 | -0.9 | -0.8 ± 0.5 | 0 of 5 | larger than the std |
| XGBoost | B1 - B3 | P12 | AUROC | +0.1 | -0.2 | -0.3 | -0.2 | -0.0 | -0.1 ± 0.2 | 1 of 5 | within noise |
| XGBoost | B1 - B3 | P12 | AUPRC | +0.6 | +1.0 | +0.1 | +1.6 | +1.4 | +0.9 ± 0.6 | 5 of 5 | larger than the std |
| XGBoost | B1 - B3 | P19 | AUROC | +0.1 | +0.1 | +1.3 | +0.1 | -0.3 | +0.3 ± 0.6 | 4 of 5 | within noise |
| XGBoost | B1 - B3 | P19 | AUPRC | +1.4 | +2.2 | +3.2 | +0.9 | -0.0 | +1.5 ± 1.3 | 4 of 5 | larger than the std |
| XGBoost | B1 - B3 | PAM | Accuracy | -0.4 | +0.4 | -1.3 | +0.9 | -0.2 | -0.1 ± 0.8 | 2 of 5 | within noise |
| XGBoost | B1 - B3 | PAM | Macro F1 | -0.4 | +0.4 | -1.3 | +1.0 | +0.1 | -0.1 ± 0.8 | 3 of 5 | within noise |
| TabPFN | B2 - B4 | P12 | AUROC | -0.2 | +0.3 | -0.1 | -0.8 | +0.2 | -0.1 ± 0.4 | 2 of 5 | within noise |
| TabPFN | B2 - B4 | P12 | AUPRC | +0.8 | +2.4 | -0.9 | -0.6 | +1.5 | +0.6 ± 1.4 | 3 of 5 | within noise |
| TabPFN | B2 - B4 | P19 | AUROC | +0.5 | +0.1 | +1.0 | +0.4 | +0.2 | +0.5 ± 0.3 | 5 of 5 | larger than the std |
| TabPFN | B2 - B4 | P19 | AUPRC | +2.0 | +1.0 | +3.0 | +1.4 | +0.4 | +1.6 ± 1.0 | 5 of 5 | larger than the std |
| TabPFN | B2 - B4 | PAM | Accuracy | -1.1 | -0.4 | -0.9 | -1.1 | -0.6 | -0.8 ± 0.3 | 0 of 5 | larger than the std |
| TabPFN | B2 - B4 | PAM | Macro F1 | -1.1 | -0.2 | -0.8 | -0.9 | -0.5 | -0.7 ± 0.4 | 0 of 5 | larger than the std |
| XGBoost | B2 - B4 | P12 | AUROC | -0.1 | +0.6 | -0.0 | -0.6 | -0.8 | -0.2 ± 0.5 | 1 of 5 | within noise |
| XGBoost | B2 - B4 | P12 | AUPRC | -0.5 | +3.6 | +0.9 | -0.4 | -0.4 | +0.7 ± 1.7 | 2 of 5 | within noise |
| XGBoost | B2 - B4 | P19 | AUROC | +0.6 | -0.4 | -0.1 | +0.4 | +0.8 | +0.3 ± 0.5 | 3 of 5 | within noise |
| XGBoost | B2 - B4 | P19 | AUPRC | +1.2 | +1.6 | +2.8 | +1.9 | +0.5 | +1.6 ± 0.9 | 5 of 5 | larger than the std |
| XGBoost | B2 - B4 | PAM | Accuracy | -0.9 | +0.6 | -1.3 | -0.2 | -0.6 | -0.5 ± 0.7 | 1 of 5 | within noise |
| XGBoost | B2 - B4 | PAM | Macro F1 | -0.9 | +0.5 | -1.2 | +0.0 | -0.3 | -0.4 ± 0.7 | 2 of 5 | within noise |

## 5. DAG checks

Medians over all DAGs. "Roots per column" = roots with a path of non-zero weights to the column (a value and its flag are 2 roots). "Values per layer-1 node" = values with a weight into it (for the official roots: roots). Saturated = |tanh| > 0.99 (Tanh DAGs only). ReLU zeros = share of zeros after ReLU (ReLU DAGs only).

| DAGs | Number | Roots | Roots per column | Smallest to largest | Values per layer-1 node | Constant columns of 256, mean | Std of layer-1 input | Saturated | ReLU zeros | Redraws |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 P12 | 40 | 3456 | 3456 | 432 to 3456 | 1728 | 0.0 (max 0) | 0.10 | 0.00 | 0.50 | 0 |
| D2 P12 | 40 | 3456 | 3456 | 432 to 3456 | 68 | 0.0 (max 0) | 0.10 | 0.00 | 0.49 | 0 |
| D1 P19 | 40 | 4080 | 4080 | 510 to 4080 | 2040 | 0.0 (max 0) | 0.08 | 0.00 | 0.51 | 0 |
| D2 P19 | 40 | 4080 | 4080 | 509 to 4080 | 74 | 0.0 (max 0) | 0.08 | 0.00 | 0.51 | 0 |
| D1 PAM | 40 | 20400 | 20400 | 0 to 20400 | 10200 | 0.1 (max 1) | 0.15 | 0.00 | 0.50 | 0 |
| D2 PAM | 40 | 20400 | 20400 | 0 to 20400 | 163 | 0.1 (max 1) | 0.15 | 0.00 | 0.51 | 0 |
| official random roots (label check) | 20 | 6 | 6 | 0 to 12 | 5 | 0.0 (max 0) | 0.23 | 0.00 | 0.50 | 0 |
| D1 on P12 (label check) | 20 | 3456 | 2416 | 0 to 3456 | 267 | 0.0 (max 0) | 0.15 | 0.00 | 0.50 | 0 |
| D1 on PAM (label check) | 20 | 20400 | 14277 | 0 to 20400 | 1578 | 0.0 (max 0) | 0.15 | 0.00 | 0.50 | 0 |

The 8 DAG settings (the same for D1 and D2):

| Member | Seed | Activation | Layers | Hidden | Init std | Block-wise | In clique |
|---|---|---|---|---|---|---|---|
| 0 | 0 | ReLU | 3 | 513 | 7.49 | False | False |
| 1 | 1 | Tanh | 5 | 513 | 0.131 | True | False |
| 2 | 2 | Identity | 2 | 513 | 0.079 | False | True |
| 3 | 3 | ReLU | 3 | 513 | 0.0164 | True | True |
| 4 | 4 | Tanh | 3 | 513 | 0.0576 | True | False |
| 5 | 5 | Tanh | 3 | 513 | 0.0741 | False | False |
| 6 | 6 | Identity | 4 | 513 | 0.146 | False | True |
| 7 | 7 | ReLU | 6 | 513 | 0.0618 | False | False |

Values outside the float32 range in test rows only (set to missing): 0.

## 6. My choices and problems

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

