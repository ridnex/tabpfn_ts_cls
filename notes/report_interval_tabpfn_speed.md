# Interval method + faster TabPFN-3: report

Status 2026-10-29. All times are on V100 unless marked otherwise.

---

## 1. Our preprocessing: the interval method

Code: `src/tsfm/model/intervals.py`, eval `scripts/eval_raindrop.py --method interval`.

1. **Draw 512 random "questions" once.** Each question = (channel, window, stat):
   - channel: uniform;
   - window length: log-uniform in [max(3, L/64), L], start uniform;
   - stat: one of mean, std, min, max, last, slope, count.
2. **Answer each question using only the measured points** in that window. No interpolation and no filling.
3. **An empty window gives NaN.** TabPFN handles NaN itself. `count` is 0, never NaN.
4. **One series becomes one row** of 512 columns, plus static columns such as age.
5. Train series are the context rows (with labels) and test series are the query rows. TabPFN-3 classifies them in one pass, with no training.
6. **8 members**, each with a new seed (a new set of 512 questions). Their predictions are averaged.

Why it fits irregular data:
- the columns are fixed;
- missing values are kept as they are;
- value levels are kept, because there is no z-normalisation.

---

## 2. Best results (Raindrop protocol, 5 splits, mean ± std)

| Method | P12 AUROC | P12 AUPRC | P19 AUROC | P19 AUPRC |
|---|---|---|---|---|
| **Ours, interval K=512 × 8** | **88.3 ± 1.0** | **59.1 ± 2.7** | **90.7 ± 2.3** | **59.8 ± 4.4** |
| RocketPFN, no norm | 86.6 ± 0.9 | 54.3 ± 1.9 | 90.2 ± 2.5 | 59.5 ± 3.6 |
| Flat TabPFN-3 (raw values) | 80.7 ± 0.9 | 41.5 ± 2.7 | 85.3 ± 1.8 | 45.6 ± 3.9 |
| MTM (KDD 25, published) | 88.0 | 58.6 | 90.3 | 58.3 |

Time per split: P12 207 s, P19 710–790 s.

---

## 3. Making TabPFN-3 faster: distilled students

Idea:
- change attention inside TabPFN-3;
- distil the student from the original model (the teacher) on synthetic data only (50% TabICL tables, 50% time series → NaN → interval features);
- use the student with the interval method.

| Student | Change | P12 AUROC / AUPRC | P19 AUROC / AUPRC | P19 time |
|---|---|---|---|---|
| Teacher | – | 88.3 / 59.0 | 90.7 / 59.8 | 793 s |
| v1 | S2 block-local (chunks of 64) | 86.9 / 55.5 | 88.1 / 49.8 | 754 s |
| v2 | S2 32 inducing points + S3 18 linear / 6 full layers | 87.9 / 57.9 | 89.3 / 53.0 | 597 s |
| **v2b** | v2, trained longer | **88.0 / 58.2** | **89.5 / 54.4** | **605 s** |
| v3 | v2 + S1 inducing points 128 → 64 | 87.9 / 57.9 | 89.2 / 53.1 | 662 s |

Summary:
- **P12 is almost lossless.**
- **P19 loses about 5 AUPRC points.**
- v2b is ×1.3 faster on P19 V100 (×1.42 on Taxi), but about ×1.0 on A100, where flash attention already makes the teacher fast.

Training-free tests (P19, 2026-10-28):

| Run | AUROC | AUPRC | Time |
|---|---|---|---|
| Teacher, no column shuffle | 90.7 | 59.9 | 797 s |
| Teacher, no shuffle + sorted columns | 90.5 | 59.5 | 720 s* |
| v2b with fp16 linear attention | 89.6 | 54.4 | 599 s |

\*This job ran on another node, so the time is not comparable.

What these show:
- **Column order does not matter** to TabPFN-3.
- **fp16 is safe, but gives only about 1% speed.**
- 1 member × 4096 questions instead of 8 × 512 was worse and slower, so it was dropped.

---

## 4. Profiling (1 member, % of each stage's time)

T = teacher, v2b = student. S3 attention for v2b includes the linear attention.

### Taxi (85k train rows, 36k test rows, 512 columns)

**Stage 1**

Stage time: V100 T 360 s, V100 v2b 365 s, A100 T 156 s, A100 v2b 156 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention kernel | 52 | 52 | 24 | 24 |
| embedding | 11 | 11 | 19 | 19 |
| norm | 10 | 10 | 18 | 18 |
| projections | 11 | 11 | 16 | 16 |
| MLP | 11 | 11 | 14 | 14 |
| softmax-scaling MLP | 3 | 3 | 7 | 7 |
| glue | 2 | 2 | 2 | 2 |

**Stage 2**

Stage time: V100 T 336 s, V100 v2b 294 s, A100 T 150 s, A100 v2b 169 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention kernel | 48 | 38 | 29 | 34 |
| RoPE | 24 | 28 | 31 | 27 |
| projections | 10 | 11 | 12 | 11 |
| glue | 6 | 10 | 12 | 14 |
| MLP | 6 | 7 | 8 | 7 |
| norm | 5 | 6 | 8 | 8 |

**Stage 3**

Stage time: V100 T 428 s, V100 v2b 129 s, A100 T 81 s, A100 v2b 48 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention | 97 | 91 | 91 | 86 |
| everything else | 3 | 9 | 9 | 14 |

### P19 (31k train rows, 3.9k test rows, 518 columns)

**Stage 1**

Stage time: V100 T 37 s, V100 v2b 38 s, A100 T 19 s, A100 v2b 20 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention kernel | 47 | 47 | 21 | 20 |
| embedding | 12 | 12 | 20 | 20 |
| norm | 10 | 10 | 16 | 15 |
| projections | 12 | 12 | 16 | 16 |
| MLP | 12 | 12 | 13 | 13 |
| softmax-scaling MLP | 5 | 6 | 12 | 13 |
| glue | 2 | 2 | 2 | 2 |

**Stage 2**

Stage time: V100 T 31 s, V100 v2b 27 s, A100 T 14 s, A100 v2b 15 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention kernel | 48 | 38 | 29 | 34 |
| RoPE | 24 | 28 | 31 | 27 |
| projections | 10 | 11 | 12 | 11 |
| glue | 6 | 10 | 12 | 14 |
| MLP | 7 | 7 | 8 | 7 |
| norm | 5 | 6 | 8 | 8 |

**Stage 3**

Stage time: V100 T 16 s, V100 v2b 6 s, A100 T 4 s, A100 v2b 4 s.

| Operation | V100 T | V100 v2b | A100 T | A100 v2b |
|---|---|---|---|---|
| attention | 91 | 76 | 70 | 72 |
| everything else | 9 | 24 | 30 | 28 |

### What the profiling says

- **S3 linear attention works.** It is ×3.3 faster on Taxi V100 and ×1.7 on A100.
- **S2 inducing points do not pay off.** They are ×1.1 faster on V100 and slower on A100, and they are where v2b loses accuracy.
- **S1 + S2 are now 83–92% of model time.** S1 was not changed. RoPE in S2 is about 25–30% of S2.
- **On A100 there is no single hot spot left.** Time is spread over embedding, norm, projections, MLP and RoPE.

---

## 5. Next: v4 = new attention-free Stage 1 + original S2 + hybrid S3

Plan agreed 2026-10-29.

### Model

| Stage | v4 |
|---|---|
| S1 | **New MLP, no attention.** Column summary (from train rows) → column context; per cell `x + fc2(GELU(fc1(LayerNorm(x) + context)))`, depth 1 or 3, hidden 256 |
| S2 | Original teacher S2 (v2b's inducing S2 lost accuracy and was slower on A100) |
| S3 | Hybrid: 3 linear + 1 full attention, ×6 (full layers 3, 7, 11, 15, 19, 23), **fresh start** |

Column summary options: A = mean + std; B = + quantiles (on raw values); C = + mean per class.

### Speed check (untrained weights, 1 member, model time)

S1 time (s):

| | Teacher | depth 0 (skip) | depth 1 | depth 3 |
|---|---|---|---|---|
| P19 V100 | 37.3 | 0.4 | 2.3 | 6.1 |
| P19 A100 | 19.2 | 0.2 | 1.6 | 3.3 |
| Taxi V100 | 360.5 | 4.1 | 24.5 | 64.7 |
| Taxi A100 | 155.5 | 2.4 | 13.6 | 35.4 |

Estimated v4 model time (depth 1): P19 V100 85 → ~41 s (×2.1), P19 A100 38 → ~21 s (×1.9), Taxi V100 1136 → ~500 s (×2.3), Taxi A100 400 → ~222 s (×1.8). S2 becomes the largest stage.

### Steps

| # | Step | GPU / time | Decides |
|---|---|---|---|
| 1 | **Fit check** (synthetic only): depth 1/3 × summary A / A+B / A+B+C; best case also TS-only vs 50/50; R² on held-out synthetic + P19; plug best S1 into teacher → P19 AUROC/AUPRC (split 1) | 1 V100, ~2–3 h | depth, summary, data mix, S2 frozen or not |
| 2 | User chooses from fit check | – | – |
| 3 | Smoke test (Phase 1 + Phase 2 + 2 GPUs) | 2 V100, ~1 h | code works |
| 4 | **Phase 1** | 2 V100, 16 h | fast model, no metadata |
| 5 | **Phase 2** (auto-starts after Phase 1) | 2 V100, 8 h | does metadata help |
| 6 | Evaluation: Phase 1 (in parallel with Phase 2) and Phase 2 | V100 + A100 | user decides |

### Phase 1 (copy the teacher)

- Start: S1 from fit-check weights, S3 linear layers fresh (φ = identity).
- Trained: S1 + 18 linear layers. Frozen: S0, the 6 full layers, MLPs, decoder.
- S2: frozen if the fit check copies the teacher well; trained at lr 1e-5 (+ S2 MSE term) if the copy is only moderate.
- Loss: 1.0 × KL (final predictions) + 1.0 × MSE (S1 output per cell) + 0.1 × attention transfer.
- Data: synthetic, v2 table sizes (rows 500–30k, cols 65–2048, ≤2M cells); TS-only or 50/50 from the fit check.
- Early stopping on val KL; snapshot `step<N>.ckpt` every 4 h; `best.ckpt` usable while running.

### Phase 2 (metadata)

- Metadata goes inside S1, added to the column context (zero-initialised slots, built in from the start):
  - statistic: 7 learned vectors;
  - window start / length (fraction of the series): sine/cosine encoding;
  - channel: random group tag per task (from 64 vectors), so the model learns "same channel", not "which channel".
- Passed on the side (`model.tsfm_meta`), following TabPFN's column shuffle / grouping per member; a token's metadata = sum over its 3 columns; plain tables and extra columns get "unknown".
- Trained: metadata vectors (lr 1e-3) + S1 (lr 1e-4). Everything else frozen.
- Loss: label cross-entropy + 0.5 × KL to the teacher. Early stopping on val label loss.
- Data: 100% TS if Phase 1 was TS-only, else 80% TS + 20% tables.

### Evaluation

- P12, P19 (AUROC, AUPRC, 5 splits, mean ± std) and Taxi (accuracy, F1, balanced accuracy); 8 members; accuracy on V100.
- Time per stage (S1 / S2 / S3 / Prep / Full) on V100 and A100, speed-up vs teacher.
- Compared with the teacher and v2b.

### Later

- S2 is the next cost after S1 (RoPE ~25–30% of S2).
