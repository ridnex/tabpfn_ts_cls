# Interval method for classification

Notes from chat, 2026-10-14.
Code: `src/tsfm/model/intervals.py`, eval: `scripts/eval_pyr.py --method interval`,
`scripts/eval_raindrop_p12.py`, `scripts/eval_raindrop.py`.

---

## 1. Idea in one line

Ask every series the **same 512 random "questions"**, answer them using only
**measured points**, put the answers in one table row → **TabPFN-3** classifies in one pass.
No training.

---

## 2. How it works

1. **Pick 512 random questions once.** Each = (channel, window, stat).
   Same questions for all train and test series → **fixed columns**.
2. **Answer each question** using only the real (measured) points in that window.
   No interpolation, no filling.
3. **Empty window → NaN.** (std and slope need ≥ 2 points.) `count` is 0, never NaN.
4. **1 series → 1 row** of 512 columns (+ static columns like age, if any).
5. Train series = context rows (with labels), test series = query rows → TabPFN-3, one pass.
6. **8 members**, each with a new random seed (new 512 questions) → average predictions.

### Stats
- **base (7):** mean, std, min, max, last, slope, count
- **ext (13):** base + q10, median, q90, + stats of the change between consecutive real points
  (dmean, dmaxabs, dstd)

### How random

| Part | How drawn |
|---|---|
| Channel | uniform over channels |
| Window length | **log-uniform** in [max(3, L/64), L] |
| Window start | uniform, window fits in series |
| Stat | uniform over 7 (base) or 13 (ext) |

L = series length (steps). Example L = 1000 → length 15..1000.
Log-uniform → as many short windows as long ones (local detail + global view).

Code: `sample_questions` in `src/tsfm/model/intervals.py`.

---

## 3. Example: series → row

2 channels, 8 steps (· = not measured):
```
              t:  0   1   2   3   4   5   6   7
Patient A  HR:   80   ·  85   ·   ·  90   ·  95
           Temp: 37   ·   ·   ·  38   ·   ·   ·

Patient B  HR:   70  72   ·   ·   ·   ·   ·   ·
           Temp:  ·   ·   ·   ·   ·   ·   ·   ·
```

**Random questions (picked once, same for everyone):**

| Col | Channel | Window | Stat |
|---|---|---|---|
| Q1 | HR | t 0–3 | mean |
| Q2 | HR | t 2–7 | slope |
| Q3 | Temp | t 3–7 | max |
| Q4 | Temp | t 0–7 | count |
| Q5 | HR | t 4–7 | last |

**Answers:**

Patient A
- Q1: 80, 85 → **82.5**
- Q2: 85, 90, 95 → slope **≈ 2.0**
- Q3: 38 → **38**
- Q4: **2** measurements
- Q5: **95**

Patient B
- Q1: 70, 72 → **71**
- Q2: no HR in t 2–7 → **NaN**
- Q3: no Temp → **NaN**
- Q4: **0**
- Q5: no HR in t 4–7 → **NaN**

**Table:**

| | Q1 | Q2 | Q3 | Q4 | Q5 | label |
|---|---|---|---|---|---|---|
| A | 82.5 | 2.0 | 38 | 2 | 95 | ? |
| B | 71 | **NaN** | **NaN** | 0 | **NaN** | ? |

### Why NaN is good
- We never invent values. TabPFN reads NaN natively = "not measured".
- In medical data, **not measured is a signal** (healthy patients get fewer tests).
  NaN + `count` pass this signal to the model.

---

## 4. Where the idea comes from

"Interval methods" in time-series classification:

- **Time Series Forest (TSF)**, Deng et al. 2013: random intervals + mean/std/slope → trees.
  Closest ancestor. [arXiv 1302.2277](https://arxiv.org/abs/1302.2277)
- **CIF**, Middlehurst et al. 2020: random intervals + catch22 stats (DrCIF in HIVE-COTE 2).
  [arXiv 2008.09172](https://arxiv.org/abs/2008.09172)
- **QUANT**, Dempster et al. 2023: quantiles over fixed intervals (→ our ext quantile stats).
  [arXiv 2308.00928](https://arxiv.org/abs/2308.00928)

### What is new in ours
- **Real points only + NaN kept** → works on irregular / missing data (older methods: regular only).
- **TabPFN-3 in-context**, one pass, no training (instead of training a forest).
- **count** stat → model knows how often something was measured.

### Closest related work (searched 2026-10-14, no exact match found)
- **Nie, Wu, Kuo 2026** [arXiv 2602.19531](https://arxiv.org/abs/2602.19531): 4 whole-series stats
  on observed points (mean, std, change mean/std) + XGBoost on P12/P19/PAM. No intervals, no TabPFN.
  Must cite.
- **TS2TabPFN** [arXiv 2608.04174](https://arxiv.org/abs/2608.04174): catch22 / tsfresh / MultiROCKET
  + TabPFN 2.5. Regular data, linear interpolation for missing.
- **RocketPFN** [2606.21786](https://arxiv.org/abs/2606.21786), **TSPFN** [2608.31013](https://arxiv.org/abs/2608.31013),
  **ChorusTIC** [2608.24033](https://arxiv.org/abs/2608.24033): TabPFN / ICL for regular TS, not irregular.

---

## 5. Results (Raindrop protocol, 5 official splits)

| Method | P12 AUROC / AUPRC | P19 AUROC / AUPRC | PAM F1 |
|---|---|---|---|
| ViTST (NeurIPS 23) | 85.1 / 51.1 | 89.2 / 53.1 | 96.5 |
| TimeCHEAT (24) | 84.5 / 48.2 | 89.5 / 56.1 | 97.0 |
| ISTS-PLM (24) | 87.6 / 57.6 | 89.4 / 56.9 | 96.8 |
| KEDGN (NeurIPS 24) | 87.8 / 54.5 | 92.3 / 62.5 | – |
| GraFITi | 86.6 / 54.8 | 90.5 / 66.0 | – |
| Seq+Image SSL (AAAI 25) | 86.0 / 50.4 | 91.6 / 59.6 | **98.5** |
| MTM (KDD 25) | 88.0 / 58.6 | 90.3 / 58.3 | 97.6 |
| Stats+XGBoost (26) | 85.7 / 52.3 | 90.0 / 54.8 | 97.6 |
| DBGL (26) | 88.1 / 56.3 | **93.3 / 66.3** | 92.4 |
| RocketPFN no-norm (our run) | 86.6 / 54.3 | 90.2 / 59.5 | 98.4 |
| **Ours (K=512, base)** | **88.3 / 59.1** | 90.7 / 59.8 | 98.0 |

- **P12:** best on both.
- **P19:** behind DBGL / KEDGN / GraFITi (AUPRC ~66 vs 59.8).
- **PAM:** close second.
- Caveat: split protocols differ (DBGL / KEDGN may use own 8:1:1 split).

**PYRREGULAR (32 datasets, macro F1):** 0.803 = RocketPFN no-norm 0.803 (tie).
Wins on clinical / sparse (Garment, Mimic3, P12, PLAID), loses on gesture / motion shape data.

**Speed:** feature prep 13–35 s vs Rocket 145–246 s (CPU).

### Fast setting (chosen 2026-11-03): K=256, 8 members, 1 TabPFN estimator

Grid K {512,256,128} × members {1,2,4,8} × estimators {1,2,4,8}, 5 splits, V100
(`scripts/iv_grid.sbatch`, rows `interval_k{K}_m{M}e{E}` in `results/raindrop_{p12,p19}.csv`).

| Setting | P12 AUROC / AUPRC | P19 AUROC / AUPRC | Time P12 / P19 |
|---|---|---|---|
| K=512, 8 mem × 8 est (old default) | 88.3 / 59.1 | 90.7 / 59.8 | 206 s / 712 s |
| **K=256, 8 mem × 1 est (fast)** | **88.0 / 58.6** | **90.3 / 58.7** | **34 s / 81 s (~6–9× faster)** |

- **K is a speed/accuracy knob:** K=512 best in 31/32 cases, K=256 −0.1..−0.3 at ~1.7× less time,
  K=128 too small (P12 AUPRC −4).
- Members matter most; estimators add ~nothing once there are 8 members.
- Caveat: settings picked on the test splits → for the paper, re-pick on val (see Fairness).

---

## 6. Fairness

- **Static columns (age, gender, ...):** Raindrop, ViTST, MTM also use them → fair.
  To do: `--no-static` ablation (ViTST did one too).
- **Validation set:** we use train rows only as context; val unused. Nothing to early-stop.
  - Use val to **choose settings** (K, base vs ext) instead of looking at test → cleaner. (To do.)
  - Can tune F1 threshold on val.
  - Do **not** add val rows to context for the main table (others don't train on val).

---

## 7. Strengths / weaknesses

- ✅ Sparse, irregular, clinical data (missingness = signal)
- ✅ Fast, no training, no interpolation
- ❌ Shape / shapelet / motion patterns (UCR shapes, gestures, PAM) → conv filters (Stage 0 / Rocket) better
- Idea: combine interval columns + Stage 0 conv columns
