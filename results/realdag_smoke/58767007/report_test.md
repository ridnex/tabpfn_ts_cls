# Real DAG test: does a DAG table help TabPFN more than XGBoost?

Made 2026-12-29 20:11 UTC by scripts/realdag_report.py. All numbers in points (x100).

**Label check (can the test see a DAG effect at all?)**

- official random roots: TabPFN clearly wins (+0.16 AUROC points, 95% interval +0.15 to +0.17)
- D1 on P12: TabPFN clearly wins (+0.89 AUROC points, 95% interval +0.45 to +1.34)
- D1 on PAM: TabPFN does NOT clearly win (+0.95 AUROC points, 95% interval -1.58 to +3.48)

## 1. Status

- Parts A and B: 28 of 210 results finished (3 datasets x 5 splits x 7 tables x 2 models).
- Label check: 12 of 12 fits finished.
- Missing: P12 split 2 R0 tabpfn3; P12 split 2 R0 xgboost; P12 split 2 D1 tabpfn3; P12 split 2 D1 xgboost; P12 split 2 D2 tabpfn3; P12 split 2 D2 xgboost; P12 split 2 B1 tabpfn3; P12 split 2 B1 xgboost; P12 split 2 B2 tabpfn3; P12 split 2 B2 xgboost; P12 split 2 B3 tabpfn3; P12 split 2 B3 xgboost; P12 split 2 B4 tabpfn3; P12 split 2 B4 xgboost; P12 split 3 R0 tabpfn3; P12 split 3 R0 xgboost; P12 split 3 D1 tabpfn3; P12 split 3 D1 xgboost; P12 split 3 D2 tabpfn3; P12 split 3 D2 xgboost; P12 split 3 B1 tabpfn3; P12 split 3 B1 xgboost; P12 split 3 B2 tabpfn3; P12 split 3 B2 xgboost; P12 split 3 B3 tabpfn3; P12 split 3 B3 xgboost; P12 split 3 B4 tabpfn3; P12 split 3 B4 xgboost; P12 split 4 R0 tabpfn3; P12 split 4 R0 xgboost; P12 split 4 D1 tabpfn3; P12 split 4 D1 xgboost; P12 split 4 D2 tabpfn3; P12 split 4 D2 xgboost; P12 split 4 B1 tabpfn3; P12 split 4 B1 xgboost; P12 split 4 B2 tabpfn3; P12 split 4 B2 xgboost; P12 split 4 B3 tabpfn3; P12 split 4 B3 xgboost; P12 split 4 B4 tabpfn3; P12 split 4 B4 xgboost; P12 split 5 R0 tabpfn3; P12 split 5 R0 xgboost; P12 split 5 D1 tabpfn3; P12 split 5 D1 xgboost; P12 split 5 D2 tabpfn3; P12 split 5 D2 xgboost; P12 split 5 B1 tabpfn3; P12 split 5 B1 xgboost; P12 split 5 B2 tabpfn3; P12 split 5 B2 xgboost; P12 split 5 B3 tabpfn3; P12 split 5 B3 xgboost; P12 split 5 B4 tabpfn3; P12 split 5 B4 xgboost; P19 split 1 R0 tabpfn3; P19 split 1 R0 xgboost; P19 split 1 D1 tabpfn3; P19 split 1 D1 xgboost; P19 split 1 D2 tabpfn3; P19 split 1 D2 xgboost; P19 split 1 B1 tabpfn3; P19 split 1 B1 xgboost; P19 split 1 B2 tabpfn3; P19 split 1 B2 xgboost; P19 split 1 B3 tabpfn3; P19 split 1 B3 xgboost; P19 split 1 B4 tabpfn3; P19 split 1 B4 xgboost; P19 split 2 R0 tabpfn3; P19 split 2 R0 xgboost; P19 split 2 D1 tabpfn3; P19 split 2 D1 xgboost; P19 split 2 D2 tabpfn3; P19 split 2 D2 xgboost; P19 split 2 B1 tabpfn3; P19 split 2 B1 xgboost; P19 split 2 B2 tabpfn3; P19 split 2 B2 xgboost; P19 split 2 B3 tabpfn3; P19 split 2 B3 xgboost; P19 split 2 B4 tabpfn3; P19 split 2 B4 xgboost; P19 split 3 R0 tabpfn3; P19 split 3 R0 xgboost; P19 split 3 D1 tabpfn3; P19 split 3 D1 xgboost; P19 split 3 D2 tabpfn3; P19 split 3 D2 xgboost; P19 split 3 B1 tabpfn3; P19 split 3 B1 xgboost; P19 split 3 B2 tabpfn3; P19 split 3 B2 xgboost; P19 split 3 B3 tabpfn3; P19 split 3 B3 xgboost; P19 split 3 B4 tabpfn3; P19 split 3 B4 xgboost; P19 split 4 R0 tabpfn3; P19 split 4 R0 xgboost; P19 split 4 D1 tabpfn3; P19 split 4 D1 xgboost; P19 split 4 D2 tabpfn3; P19 split 4 D2 xgboost; P19 split 4 B1 tabpfn3; P19 split 4 B1 xgboost; P19 split 4 B2 tabpfn3; P19 split 4 B2 xgboost; P19 split 4 B3 tabpfn3; P19 split 4 B3 xgboost; P19 split 4 B4 tabpfn3; P19 split 4 B4 xgboost; P19 split 5 R0 tabpfn3; P19 split 5 R0 xgboost; P19 split 5 D1 tabpfn3; P19 split 5 D1 xgboost; P19 split 5 D2 tabpfn3; P19 split 5 D2 xgboost; P19 split 5 B1 tabpfn3; P19 split 5 B1 xgboost; P19 split 5 B2 tabpfn3; P19 split 5 B2 xgboost; P19 split 5 B3 tabpfn3; P19 split 5 B3 xgboost; P19 split 5 B4 tabpfn3; P19 split 5 B4 xgboost; PAM split 2 R0 tabpfn3; PAM split 2 R0 xgboost; PAM split 2 D1 tabpfn3; PAM split 2 D1 xgboost; PAM split 2 D2 tabpfn3; PAM split 2 D2 xgboost; PAM split 2 B1 tabpfn3; PAM split 2 B1 xgboost; PAM split 2 B2 tabpfn3; PAM split 2 B2 xgboost; PAM split 2 B3 tabpfn3; PAM split 2 B3 xgboost; PAM split 2 B4 tabpfn3; PAM split 2 B4 xgboost; PAM split 3 R0 tabpfn3; PAM split 3 R0 xgboost; PAM split 3 D1 tabpfn3; PAM split 3 D1 xgboost; PAM split 3 D2 tabpfn3; PAM split 3 D2 xgboost; PAM split 3 B1 tabpfn3; PAM split 3 B1 xgboost; PAM split 3 B2 tabpfn3; PAM split 3 B2 xgboost; PAM split 3 B3 tabpfn3; PAM split 3 B3 xgboost; PAM split 3 B4 tabpfn3; PAM split 3 B4 xgboost; PAM split 4 R0 tabpfn3; PAM split 4 R0 xgboost; PAM split 4 D1 tabpfn3; PAM split 4 D1 xgboost; PAM split 4 D2 tabpfn3; PAM split 4 D2 xgboost; PAM split 4 B1 tabpfn3; PAM split 4 B1 xgboost; PAM split 4 B2 tabpfn3; PAM split 4 B2 xgboost; PAM split 4 B3 tabpfn3; PAM split 4 B3 xgboost; PAM split 4 B4 tabpfn3; PAM split 4 B4 xgboost; PAM split 5 R0 tabpfn3; PAM split 5 R0 xgboost; PAM split 5 D1 tabpfn3; PAM split 5 D1 xgboost; PAM split 5 D2 tabpfn3; PAM split 5 D2 xgboost; PAM split 5 B1 tabpfn3; PAM split 5 B1 xgboost; PAM split 5 B2 tabpfn3; PAM split 5 B2 xgboost; PAM split 5 B3 tabpfn3; PAM split 5 B3 xgboost; PAM split 5 B4 tabpfn3; PAM split 5 B4 xgboost

## 2. Label check

The label is a node of the DAG (split at its train median, official noise on). 1,000 train and 1,000 test rows, one table per DAG.

| Roots | DAGs | TabPFN AUROC | XGBoost AUROC | TabPFN - XGBoost | 95% bootstrap interval | TabPFN better in |
|---|---|---|---|---|---|---|
| official random roots | 2 | 75.3 ± 34.8 | 75.1 ± 34.8 | +0.16 | [+0.15, +0.17] | 2 of 2 |
| D1 on P12 | 2 | 66.3 ± 23.8 | 65.4 ± 23.2 | +0.89 | [+0.45, +1.34] | 2 of 2 |
| D1 on PAM | 2 | 66.6 ± 21.1 | 65.7 ± 17.5 | +0.95 | [-1.58, +3.48] | 1 of 2 |

## 3. Results

Mean ± std over 5 splits. R0 is one table; the others average 2 members.

### P12

| Table | AUROC TabPFN | AUROC XGBoost | AUROC TabPFN - XGBoost | AUPRC TabPFN | AUPRC XGBoost | AUPRC TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | 77.3 (1 splits) | 70.3 (1 splits) | +7.0 (1 splits) | 32.0 (1 splits) | 29.6 (1 splits) | +2.4 (1 splits) |
| D1 DAG, original | 69.0 (1 splits) | 61.7 (1 splits) | +7.3 (1 splits) | 26.1 (1 splits) | 16.6 (1 splits) | +9.5 (1 splits) |
| D2 DAG, layer-1 selection | 66.6 (1 splits) | 65.8 (1 splits) | +0.9 (1 splits) | 20.1 (1 splits) | 20.5 (1 splits) | -0.4 (1 splits) |
| B1 interval | 79.2 (1 splits) | 75.8 (1 splits) | +3.4 (1 splits) | 32.0 (1 splits) | 36.2 (1 splits) | -4.2 (1 splits) |
| B2 interval + mixing | 76.8 (1 splits) | 82.2 (1 splits) | -5.5 (1 splits) | 25.6 (1 splits) | 29.4 (1 splits) | -3.8 (1 splits) |
| B3 scattered | 82.2 (1 splits) | 76.8 (1 splits) | +5.4 (1 splits) | 38.7 (1 splits) | 30.3 (1 splits) | +8.5 (1 splits) |
| B4 scattered + mixing | 82.6 (1 splits) | 77.2 (1 splits) | +5.3 (1 splits) | 38.5 (1 splits) | 41.4 (1 splits) | -2.9 (1 splits) |

### P19

| Table | AUROC TabPFN | AUROC XGBoost | AUROC TabPFN - XGBoost | AUPRC TabPFN | AUPRC XGBoost | AUPRC TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | missing | missing | missing | missing | missing | missing |
| D1 DAG, original | missing | missing | missing | missing | missing | missing |
| D2 DAG, layer-1 selection | missing | missing | missing | missing | missing | missing |
| B1 interval | missing | missing | missing | missing | missing | missing |
| B2 interval + mixing | missing | missing | missing | missing | missing | missing |
| B3 scattered | missing | missing | missing | missing | missing | missing |
| B4 scattered + mixing | missing | missing | missing | missing | missing | missing |

### PAM

| Table | Accuracy TabPFN | Accuracy XGBoost | Accuracy TabPFN - XGBoost | Macro F1 TabPFN | Macro F1 XGBoost | Macro F1 TabPFN - XGBoost |
|---|---|---|---|---|---|---|
| R0 raw points | 82.8 (1 splits) | 60.0 (1 splits) | +22.8 (1 splits) | 85.0 (1 splits) | 58.1 (1 splits) | +26.9 (1 splits) |
| D1 DAG, original | 54.8 (1 splits) | 39.2 (1 splits) | +15.6 (1 splits) | 57.0 (1 splits) | 37.6 (1 splits) | +19.4 (1 splits) |
| D2 DAG, layer-1 selection | 55.6 (1 splits) | 44.4 (1 splits) | +11.2 (1 splits) | 58.9 (1 splits) | 46.7 (1 splits) | +12.2 (1 splits) |
| B1 interval | 92.0 (1 splits) | 90.4 (1 splits) | +1.6 (1 splits) | 93.6 (1 splits) | 92.1 (1 splits) | +1.4 (1 splits) |
| B2 interval + mixing | 90.8 (1 splits) | 87.6 (1 splits) | +3.2 (1 splits) | 92.4 (1 splits) | 89.2 (1 splits) | +3.1 (1 splits) |
| B3 scattered | 93.6 (1 splits) | 92.8 (1 splits) | +0.8 (1 splits) | 94.5 (1 splits) | 93.9 (1 splits) | +0.7 (1 splits) |
| B4 scattered + mixing | 92.4 (1 splits) | 92.0 (1 splits) | +0.4 (1 splits) | 93.9 (1 splits) | 93.0 (1 splits) | +0.9 (1 splits) |

## 4. Paired differences per split

"Positive" = number of splits above 0. The last column only compares the mean with the std of the 5 differences: "within noise" means |mean| <= std. It is not a significance test.

### Does the DAG table change the gap? (gap = TabPFN - XGBoost)

| Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|
| gap D1 - gap R0, 2 members | P12 | AUROC | +0.3 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 2 members | P12 | AUPRC | +7.1 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 2 members | P19 | AUROC | - | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 2 members | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 2 members | PAM | Accuracy | -7.2 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 2 members | PAM | Macro F1 | -7.5 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | P12 | AUROC | -3.1 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | P12 | AUPRC | +1.8 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | P19 | AUROC | - | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | PAM | Accuracy | -15.2 | - | - | - | - | missing |  |  |
| gap D1 - gap R0, 1 member | PAM | Macro F1 | -18.6 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | P12 | AUROC | -6.1 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | P12 | AUPRC | -2.8 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | P19 | AUROC | - | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | PAM | Accuracy | -11.6 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 2 members | PAM | Macro F1 | -14.8 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | P12 | AUROC | -6.9 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | P12 | AUPRC | -2.6 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | P19 | AUROC | - | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | PAM | Accuracy | -20.4 | - | - | - | - | missing |  |  |
| gap D2 - gap R0, 1 member | PAM | Macro F1 | -22.4 | - | - | - | - | missing |  |  |

### Does layer-1 selection help? (D2 - D1)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | D2 - D1 | P12 | AUROC | -2.4 | - | - | - | - | missing |  |  |
| TabPFN | D2 - D1 | P12 | AUPRC | -6.0 | - | - | - | - | missing |  |  |
| TabPFN | D2 - D1 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| TabPFN | D2 - D1 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| TabPFN | D2 - D1 | PAM | Accuracy | +0.8 | - | - | - | - | missing |  |  |
| TabPFN | D2 - D1 | PAM | Macro F1 | +2.0 | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | P12 | AUROC | +4.0 | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | P12 | AUPRC | +3.9 | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | PAM | Accuracy | +5.2 | - | - | - | - | missing |  |  |
| XGBoost | D2 - D1 | PAM | Macro F1 | +9.2 | - | - | - | - | missing |  |  |

### Does mixing help? (B2 - B1, B4 - B3)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | B2 - B1 | P12 | AUROC | -2.5 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B1 | P12 | AUPRC | -6.4 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B1 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| TabPFN | B2 - B1 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| TabPFN | B2 - B1 | PAM | Accuracy | -1.2 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B1 | PAM | Macro F1 | -1.2 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | P12 | AUROC | +6.4 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | P12 | AUPRC | -6.8 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | PAM | Accuracy | -2.8 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B1 | PAM | Macro F1 | -2.9 | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | P12 | AUROC | +0.4 | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | P12 | AUPRC | -0.2 | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | PAM | Accuracy | -1.2 | - | - | - | - | missing |  |  |
| TabPFN | B4 - B3 | PAM | Macro F1 | -0.7 | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | P12 | AUROC | +0.4 | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | P12 | AUPRC | +11.2 | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | PAM | Accuracy | -0.8 | - | - | - | - | missing |  |  |
| XGBoost | B4 - B3 | PAM | Macro F1 | -0.9 | - | - | - | - | missing |  |  |

### Do neighbouring points matter? (B1 - B3, B2 - B4)

| Model | Difference | Dataset | Metric | s1 | s2 | s3 | s4 | s5 | Mean ± std | Positive | Size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | B1 - B3 | P12 | AUROC | -3.0 | - | - | - | - | missing |  |  |
| TabPFN | B1 - B3 | P12 | AUPRC | -6.7 | - | - | - | - | missing |  |  |
| TabPFN | B1 - B3 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| TabPFN | B1 - B3 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| TabPFN | B1 - B3 | PAM | Accuracy | -1.6 | - | - | - | - | missing |  |  |
| TabPFN | B1 - B3 | PAM | Macro F1 | -1.0 | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | P12 | AUROC | -1.0 | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | P12 | AUPRC | +6.0 | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | PAM | Accuracy | -2.4 | - | - | - | - | missing |  |  |
| XGBoost | B1 - B3 | PAM | Macro F1 | -1.7 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | P12 | AUROC | -5.8 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | P12 | AUPRC | -12.9 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | PAM | Accuracy | -1.6 | - | - | - | - | missing |  |  |
| TabPFN | B2 - B4 | PAM | Macro F1 | -1.5 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | P12 | AUROC | +5.0 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | P12 | AUPRC | -12.0 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | P19 | AUROC | - | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | P19 | AUPRC | - | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | PAM | Accuracy | -4.4 | - | - | - | - | missing |  |  |
| XGBoost | B2 - B4 | PAM | Macro F1 | -3.7 | - | - | - | - | missing |  |  |

## 5. DAG checks

Medians over all DAGs. "Roots per column" = roots with a path of non-zero weights to the column (a value and its flag are 2 roots). "Values per layer-1 node" = values with a weight into it (for the official roots: roots). Saturated = |tanh| > 0.99 (Tanh DAGs only). ReLU zeros = share of zeros after ReLU (ReLU DAGs only).

| DAGs | Number | Roots | Roots per column | Smallest to largest | Values per layer-1 node | Constant columns of 256, mean | Std of layer-1 input | Saturated | ReLU zeros | Redraws |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 P12 | 2 | 3456 | 2419 | 691 to 3456 | 1037 | 0.0 (max 0) | 4.97 | 0.00 | 0.51 | 0 |
| D2 P12 | 2 | 3456 | 2419 | 681 to 3456 | 55 | 0.0 (max 0) | 4.87 | 0.00 | 0.51 | 0 |
| D1 PAM | 2 | 20400 | 14280 | 4080 to 20400 | 6120 | 0.0 (max 0) | 7.40 | 0.00 | 0.50 | 0 |
| D2 PAM | 2 | 20400 | 14280 | 3705 to 20400 | 134 | 0.0 (max 0) | 7.29 | 0.00 | 0.51 | 0 |
| official random roots (label check) | 2 | 6 | 6 | 5 to 8 | 6 | 0.0 (max 0) | 8.51 | 0.00 | 0.48 | 0 |
| D1 on P12 (label check) | 2 | 3456 | 2419 | 691 to 3456 | 1037 | 0.0 (max 0) | 5.47 | 0.00 | 0.51 | 0 |
| D1 on PAM (label check) | 2 | 20400 | 14280 | 4080 to 20400 | 6120 | 0.0 (max 0) | 7.43 | 0.00 | 0.50 | 0 |

The 8 DAG settings (the same for D1 and D2):

| Member | Seed | Activation | Layers | Hidden | Init std | Block-wise | In clique |
|---|---|---|---|---|---|---|---|
| 0 | 0 | ReLU | 3 | 513 | 7.49 | False | False |
| 1 | 1 | Tanh | 5 | 513 | 0.131 | True | False |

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
- A DAG is redrawn if the label is almost constant (fewer than 50 rows in one class).
- DAGs whose label is almost pure noise are kept (both models are near 50 there). They pull the mean difference towards 0.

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


