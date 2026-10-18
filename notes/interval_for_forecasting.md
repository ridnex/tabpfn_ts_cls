# Interval method for forecasting

Notes from chat, 2026-10-14. Idea only, nothing tested yet.

---

## 1. Recap: interval method (classification)

- Ask every series the same **512 random "questions"**: (channel, window, stat).
  - stat ∈ mean, std, min, max, last, slope, count
  - window length log-uniform in [max(3, L/64), L], start uniform
- Answer using **real (measured) points only**. Empty window → **NaN** (count → 0).
- 1 series → 1 row with fixed 512 columns → TabPFN, one pass, no training.
- 8 members with new random questions, averaged.

---

## 2. What forecasting is

- Given the **past** of a series, predict its **future**.
- t = "now" (last known moment), t + h = h steps into the future.
- Usually we predict **next n values** (h = 1..n), not just one.

```
past (known) ─────────────────────► │ ◄── future (unknown)
hour: 1  2  3 ... 98  99  100       │  101  102  103
                              "now" = t
```

How people train / test:
- Split by **time** (train = early part, test = later part). Never random.
- Model never sees the future during training.
- Metrics: MSE / MAE (point), CRPS (probabilistic).

---

## 3. What changes vs classification

1. **Windows end at "now".**
   Questions are "mean of the **last** 8 steps", not "mean of steps 10–50".
   Each row has a different "now", so questions must move with it.
2. **Predict the change, not the value.**
   Target = (y(t+h) − last) / std. Then convert back: forecast = last + change × std.
3. **One row per future step.**
   Same past, different h (h = 1..n) → n rows, predicted in one pass.

---

## 4. What we add

| # | Addition | Why |
|---|---|---|
| 1 | **Weighted budget**: ~50% questions on target channel, rest on other channels | target's own past matters most |
| 2 | **Exact lags**: target at t−1, t−2, t−4, t−8 | stats lose order; lags keep it |
| 3 | **Seasonal lag**: target one period before t + h | often the strongest column |
| 4 | **Time columns**: h, hour/day of t + h, time since last measurement | |
| 5 | **Context rows**: many earlier "now"s | more training rows |

Optional later: cross-channel questions (diff / ratio / corr of 2 channels),
lead-lag (shifted sensor windows), event stats (time since big change),
known-future channels at t + h.

One row:
```
[target lags + seasonal] [target questions ~50%] [other-channel questions ~50%] [h, time] → (y−last)/std
```

---

## 5. Two options for building the table

Both: **each row = (past summary, h) → change**. Only the source of rows differs.
(Examples use simple columns `last`, `mean_last3`, `h`; real version uses the 512 questions + lags, and divides target by std.)

### Option A: Local (one long series)

Use only this series' own past. Good when history is long (e.g. KE02, years of data).

Data, one well, hourly:
```
hour:  1   2   3   4   5   6   7   8   9   10
value: 10  12  11  13  15  14  16  18  17  19
```
Goal: now = 10, predict hours 11 and 12 (h = 1, 2).

**Train rows** (pretend "now" was earlier → future is known):

| now | last | mean_last3 | h | target |
|---|---|---|---|---|
| 5 | 15 | 13 | 1 | 14−15 = **−1** |
| 5 | 15 | 13 | 2 | 16−15 = **+1** |
| 6 | 14 | 14 | 1 | 16−14 = **+2** |
| 6 | 14 | 14 | 2 | 18−14 = **+4** |
| 7 | 16 | 15 | 1 | 18−16 = **+2** |
| 7 | 16 | 15 | 2 | 17−16 = **+1** |
| 8 | 18 | 16 | 1 | 17−18 = **−1** |
| 8 | 18 | 16 | 2 | 19−18 = **+1** |

**Test rows** (real now):

| now | last | mean_last3 | h | target |
|---|---|---|---|---|
| 10 | 19 | 18 | 1 | **?** |
| 10 | 19 | 18 | 2 | **?** |

If TabPFN predicts +1, +2 → forecast **20, 21**.

### Option B: Global (many short series, e.g. P12)

Each patient has only 24 h, too few rows alone → borrow rows from other patients.
Train patients: history + known next 24 h. Test patient: history only.

```
Patient A: HR history ... 80 82 85 | future: 86 88  (known)
Patient B: HR history ... 90 88 87 | future: 85 84  (known)
Patient C: HR history ... 70 71 70 | future: 72 71  (known)
Patient D: HR history ... 95 97 99 | future: ?  ?   (test)
```

**Train rows** (one per patient × h):

| patient | last | mean_last3 | h | target |
|---|---|---|---|---|
| A | 85 | 82.3 | 1 | **+1** |
| A | 85 | 82.3 | 2 | **+3** |
| B | 87 | 88.3 | 1 | **−2** |
| B | 87 | 88.3 | 2 | **−3** |
| C | 70 | 70.3 | 1 | **+2** |
| C | 70 | 70.3 | 2 | **+1** |

**Test rows:**

| patient | last | mean_last3 | h | target |
|---|---|---|---|---|
| D | 99 | 97 | 1 | **?** |
| D | 99 | 97 | 2 | **?** |

TabPFN learns from others "rising HR keeps rising a bit" → e.g. +2, +3 → **101, 102**.

### Local vs global

| | Context = | Use when |
|---|---|---|
| Local | same series, earlier "now"s | long history |
| Global | other series, same "now" | short series |
| Mixed | both | often best |

---

## 6. Code shape

```python
reg = TabPFNRegressor().fit(X_train, y_train)   # train rows
change = reg.predict(X_test)                    # test rows
forecast = last + change * std
```

---

## 7. Channels

- Our method fits channels naturally: channel is already part of each question; NaN handles different sampling rates; TabPFN ignores useless columns.
- Risk: column budget (~500–1000 cols) → many channels = fewer questions each → **weighted budget**.
- Past-only channels (most sensors): use their past. Known-future channels (schedules, setpoints): also add their values at t + h.
