# TabPFN-3 for Time Series Classification — Experiment Report

Chronological record of the project: goal, method, each experiment, its result,
the problem it revealed, and what we tried next.

All UCR numbers: **mean accuracy over 92 UCR datasets × 30 resamples**
(per-dataset mean over resamples, then mean over datasets), unless noted.

---

## 1. Goal and idea

**Goal.** Make TabPFN-3 (arXiv 2605.13986) classify time series *natively*:
- one forward pass, in-context learning (the train set is the context);
- no training on the target dataset;
- no external feature engineering (e.g. ROCKET outside the model).

Target: reach or beat **RocketPFN (0.895)**, and approach HC2 (0.900).

**TabPFN-3 in short** (53M params):
- Input: each column grouped with 2 cyclically shifted neighbours → cell embedding;
  train rows get a target-aware embedding.
- **Stage 1** — per column: induced self-attention (128 inducing points) over rows → learns each feature's distribution.
- **Stage 2** — per row: 4 CLS tokens attend over that row's features (RoPE) → fixed-size row embedding.
- **Stage 3** — ICL transformer, 24 layers: test rows attend to train rows.
- **Decoder** — soft nearest-neighbour retrieval over train labels (up to 160 classes).
- Pretrained only on synthetic tabular data (SCM prior); the paper reports no accuracy on synthetic data, only on real benchmarks.

**Constraint we kept:** finetune on **synthetic data only** (no real data).

---

## 2. Baselines (from our TabPFN benchmark repo / published)

| method | description | UCR |
|---|---|---|
| Flat TabPFN-3 | raw series as a table (column = timestep), default 8 estimators | 0.844 |
| RocketPFN | 10 groups × 1000 random ROCKET kernels → frozen TabPFN; ~100 forward passes | 0.895 |
| HC2 (published) | HIVE-COTE 2.0, state-of-the-art ensemble | 0.900 |

---

## 3. Finetuning setup (shared by all experiments)

- **Loss:** PFN loss — sample a synthetic dataset, split into context (train) and query (test) rows, cross-entropy on query rows.
- **Two phases:**
  - **Phase A** — train only the new module; TabPFN-3 frozen (5k steps, lr 1e-4).
  - **Phase B** — train everything, init from Phase A best (20k steps, lr 1e-5).
- AdamW, warmup + cosine to 10%, bf16, gradient checkpointing, grad-clip 1.0, 8 datasets per step.
- Validation every 500 steps on 256 fixed synthetic tasks; best checkpoint chosen on synthetic val loss (never on UCR).
- Hardware: 1 × A100 per job (KAUST Ibex).

---

## 4. Experiment 1 — Stage 1b (local time attention), window 32

**Idea.** In flat TabPFN, columns = timesteps but no stage mixes neighbouring timesteps.
Add **Stage 1b** between Stage 1 and Stage 2: windowed self-attention across
neighbouring timesteps (window 32, RoPE), zero-initialised (starts as identity).

**Data (v1 synthetic prior), 3 families, generated on the fly on GPU:**
- *shapes* — class-specific motifs placed in noise;
- *signals* — sine / AR(2) / Gaussian-process series with class-dependent parameters;
- *labeler* — random series labelled by a random CNN.

**Result.**
- Synthetic val acc: 0.53 → **0.71** (learned a lot on synthetic data).
- **UCR: 0.853** (+0.009 vs flat 0.844).
- Big gains on shape datasets (ShapeletSim +0.46); losses on spectrum-like datasets (EthanolLevel −0.42, Beef).

**Problem.** A large synthetic gain gave only a small UCR gain.

---

## 5. Experiment 2 — Stage 1b, window 128

**Idea.** Maybe the window was too short for long patterns.

**Result.** UCR **0.850** (no gain vs window 32).

**Problem.** Window size is not the bottleneck.

---

## 6. Experiment 3 — Stage 1b + 8 "time-safe" estimators

**Idea.** TabPFN normally ensembles 8 estimators with feature shuffling, but
shuffling destroys time order. Instead: 8 views with small time shifts / amplitude scaling.

**Result (resample 0 only).** 0.839 → 0.840 — no gain.

---

## 7. Experiment 4 — Parallel temporal branch (Codex)

**Idea.** Instead of a serial Stage 1b, add a parallel branch: temporal tokens
from dilated convolutions (dilations 1, 2, 4, 8), fed to Stage 2 through a
learned gate (initial bias −12). Data: v1 + new *sensitive* tasks
(position / amplitude / frequency / phase / interval / mean / variance / slope).

**Result.**
- Synthetic val acc 0.74 → 0.83.
- **UCR 0.847** (−0.005 vs Stage 1b w32).

**Problems.**
- The gates stayed at −12 → the branch was **never used** (no gradient through a closed gate).
- The *sensitive* tasks were solved at 99–100% → no learning signal.

---

## 8. Diagnosis after Experiments 1–4

1. **Mismatch.** Column = timestep. If the same pattern appears at a different
   position, two rows look completely different to TabPFN, which compares
   columns one by one. RocketPFN works because its columns mean
   "how much does pattern *k* appear" — the same meaning in every row.
2. **Prior too easy / narrow.** Synthetic accuracy kept rising, UCR stayed ~0.85.

**Decision:** replace timesteps with pattern features *inside* the model, and make the synthetic data harder and more varied.

---

## 9. Experiment 5 — Stage 0: learned MultiRocket inside TabPFN-3 (512 and 1024 columns)

**Architecture.**
```
series (any length) ─► Stage 0: dilated conv filters
                        half frozen random + half trainable, kernel 9, dilations 2^0..2^7
                        4 MultiRocket stats per filter:
                          PPV  (how often it fires)   MPV  (how strongly)
                          MIPV (where, relative)      LSPV (longest firing run)
                     ─► fixed-width feature row ─► original TabPFN-3 (Stage 1 → 2 → 3)
```
- No raw timesteps, no Stage 1b. Starts from the original TabPFN-3 checkpoint.
- **512 columns:** 64 random + 64 trainable filters × 4 stats.
- **1024 columns:** 128 random + 128 trainable filters × 4 stats.
- Everything is one model, one forward pass.

**Data (v2 synthetic prior, "hard"), 7 families, equal mix:**
shapes (harder: shared motifs, weaker signal, distractors), signals (smaller class separation),
labeler, sensitive (harder), and new *spectro* (peaks on a baseline), *ecg* (quasi-periodic beats),
*outline* (radial profile of a shape, random rotation).
Nuisance: time-warp (p=0.3), random background (p=0.3), per-series z-norm (p=0.7).
Untrained accuracy per family: 0.45–0.69 (target was 0.6–0.9).

**Training.** Phase A: trainable filters only, lr 1e-4, 5k steps. Phase B: all, lr 1e-5, 20k steps. EMA 0.999.
Time: 512 → A 3.9 h + B 18 h; 1024 → A 5 h + B 22 h.

**Bug fixed on the way.** TabPFN's internal scaler computes std with gradients;
a filter that never fires gives a constant column → NaN gradient. Fixed by fitting the scaler on detached input.

**Result.**

| model | synthetic val acc | UCR |
|---|---|---|
| Stage 0 512 | 0.564 → 0.589 | **0.887** |
| Stage 0 1024 | 0.570 → 0.590 | **0.890** |

- **+0.034 over Stage 1b w32**, +0.044 over flat — the biggest jump in the project.
- Best gains vs Stage 1b: EthanolLevel +0.29, CinCECGTorso +0.19, InlineSkate +0.13.

**Problem.** Synthetic accuracy barely moved (+0.025), yet UCR jumped. So: what exactly helped — the features, or the training?

---

## 10. Experiment 6 — Stage 0 without finetuning (Phase A checkpoint)

**Idea.** In Phase A, TabPFN was frozen and the filters barely moved → it is ≈ "no finetuning".

**Result.** UCR **0.882** vs 0.887 after Phase B.

**Conclusion.** Finetuning added only **+0.005**. The gain comes mainly from the **filter features**, not from training.

---

## 11. Experiment 7 — Ensembling (8 estimators)

**Idea.** Stage 0 columns are pattern features, not timesteps, so TabPFN's own
ensemble trick (shuffle columns + class labels) is safe again.
Stage 0 runs once; TabPFN runs 8 times; probabilities are averaged.

**Result.**

| model | 1 estimator | 8 estimators |
|---|---|---|
| Stage 0 512 | 0.887 | **0.892** |
| Stage 0 1024 | 0.890 | **0.8948** |

**Stage 0 1024 + 8 estimators = RocketPFN level (0.8954, Δ −0.0006)**,
with 256 filters and 8 passes vs RocketPFN's 10,000 kernels and ~100 passes.

---

## 12. Experiment 8 — Which filters help? (ablation)

**Filter drift.** Trainable filters moved **< 1%** from their random init
(0.6% after A, 0.7% after B) → effectively still random (learning rate too low).

**Knockouts on UCR (512 model, 5 resamples, full = 0.885):**

| variant | Δ vs full |
|---|---|
| trainable filters reset to init | −0.0005 (no effect) |
| random half only | −0.004 |
| trainable half only | −0.003 |
| drop PPV / MPV / MIPV / LSPV | −0.006 / −0.006 / −0.003 / −0.004 |
| only MIPV / only LSPV | −0.041 / −0.035 |

**Conclusion.** Random vs "trainable" doesn't matter — both are random. More filters help; every stat helps; PPV and MPV are strongest.

---

## 13. Ranking vs published methods (92 datasets, 30 resamples)

| rank | method | avg rank | acc |
|---|---|---|---|
| 1 | HC2 | 2.90 | 0.9005 |
| 2 | RocketPFN | 3.29 | 0.8954 |
| **3** | **Ours (Stage 0 1024 + 8 est)** | **3.71** | **0.8948** |
| 4 | TS-CHIEF | 4.25 | 0.8843 |
| 5 | ROCKET | 4.51 | 0.8818 |
| 6 | InceptionTime | 4.62 | 0.8799 |
| 7 | DrCIF | 4.73 | 0.8841 |

vs HC2: 33 wins / 55 losses / 4 ties, Wilcoxon p = 0.026 (HC2 significantly better).
RocketPFN vs HC2 was p = 0.14 (not significant).

---

## 14. Experiment 9 — Is the synthetic data learnable? (data check)

**Idea.** Compare on the same synthetic tasks (32 per family): flat TabPFN-3,
Stage 0 A, Stage 0 B, and **MultiRocket + ridge** as a strong reference.
If Rocket ≫ ours → learnable, room to learn. If both are low → mostly noise.

**Result.**

| family | flat | Stage 0 A | Stage 0 B | MultiRocket | Rocket − B |
|---|---|---|---|---|---|
| shapes | 0.407 | 0.444 | 0.468 | 0.454 | −0.014 |
| signals | 0.414 | 0.496 | 0.508 | 0.495 | −0.013 |
| labeler | 0.515 | 0.586 | 0.613 | 0.566 | −0.047 |
| sensitive | 0.546 | 0.591 | 0.573 | 0.553 | −0.019 |
| spectro | 0.652 | 0.656 | 0.672 | 0.664 | −0.008 |
| ecg | 0.346 | 0.583 | 0.586 | 0.611 | +0.024 |
| outline | 0.589 | 0.703 | 0.717 | 0.698 | −0.019 |

**Conclusion.** On every family, even MultiRocket is as low as our model →
the v2 data is **too noisy**: there is little left to learn. This explains
why finetuning added only +0.005. Harder ≠ better; the data must be
**hard but learnable**.

---

## 15. Current problem: novelty vs RocketPFN

- With random filters, Stage 0 is essentially **MultiRocket features + TabPFN** —
  the same idea as RocketPFN, just inside the model. Finetuning adds little.
- This is not enough for a paper: "inside the model" alone is a small change.
- We need something that **learns** and that RocketPFN cannot do.

---

## 16. Next steps

1. **Run Y — better data + learning filters** (in progress):
   - retune synthetic data so Rocket ≫ our model (learnable signal): lower noise / larger class separation;
   - filter learning rate 1e-3 (was 1e-4 / 1e-5), start from Stage 0 512 B;
   - chain: Phase A → Phase B → UCR eval (1 and 8 estimators).
2. **Idea 1 (main novelty candidate): in-context kernels.**
   The model **generates dataset-specific filters from the labelled training series**
   in the same forward pass (shapelet discovery by in-context learning, no search,
   no training on the target). Keep half random filters as a safety net.
   Needed proof: generated filters beat random ones at the same (or much smaller) count.
3. Other architecture ideas: column-ID embedding (column *k* always means the same filter),
   first-difference series in Stage 0 (as in MultiRocket), different filter seeds per estimator
   (RocketPFN-style ensemble, no training needed), native multivariate / variable-length series.

---

## 17. Summary table (all UCR results)

| # | experiment | UCR |
|---|---|---|
| – | Flat TabPFN-3 | 0.844 |
| 1 | Stage 1b w32 | 0.853 |
| 2 | Stage 1b w128 | 0.850 |
| 3 | Stage 1b + 8 time-safe views (resample 0) | 0.839 → 0.840 |
| 4 | Parallel temporal branch | 0.847 |
| 6 | Stage 0 512, no finetuning (Phase A) | 0.882 |
| 5 | Stage 0 512 | 0.887 |
| 5 | Stage 0 1024 | 0.890 |
| 7 | Stage 0 512 + 8 estimators | 0.892 |
| 7 | **Stage 0 1024 + 8 estimators** | **0.8948** |
| – | RocketPFN | 0.8954 |
| – | HC2 | 0.9005 |

**Key messages**
1. Raw timesteps as columns don't work well, even with temporal attention (+0.009 at best).
2. Pattern features inside the model work: +0.05 over flat, RocketPFN level at much lower compute.
3. Finetuning and learned filters add little so far — the filters stayed random and the synthetic data was too noisy to teach much.
4. Next: learnable-but-hard data, and in-context kernel generation for real novelty.
