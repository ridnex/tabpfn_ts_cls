"""MIMIC-III v1.4 in-hospital mortality from the first 48 h (mimic3-benchmarks style), Raindrop-like npz.

    python scripts/prep_mimic3.py [--max-chart-rows N]   # N > 0: quick test on the first N CHARTEVENTS rows

Cohort: adult (>= 18) first ICU stay of each admission, ICU LOS >= 48 h, not dead before 48 h, >= 1
observation in the window. Label = ADMISSIONS.HOSPITAL_EXPIRE_FLAG.
Series: the 17 mimic3-benchmarks variables (itemid_to_variable_map.csv, STATUS ready; CHARTEVENTS + LABEVENTS),
benchmark unit cleaning + variable_ranges.csv (outlier -> NaN, clip to valid), 48 hourly bins from INTIME,
LAST value per bin, empty bin = NaN (nothing filled). Static: age, sex (M=1), first height, first weight.
Splits: 5 x StratifiedGroupKFold(10, shuffle, random_state=k) by SUBJECT_ID: fold 0 test, 1 val, rest train.
Prints aggregates only (counts, rates); no rows or IDs.
-> data/mimic3/mimic3_ihm.npz (git-ignored)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/ibex/user/zharkyy/data/physionet/physionet.org/files/mimiciii/1.4")
RES = ROOT / "data" / "mimic3" / "resources"
OUT = ROOT / "data" / "mimic3" / "mimic3_ihm.npz"
VARS = ["Capillary refill rate", "Diastolic blood pressure", "Fraction inspired oxygen",
        "Glascow coma scale eye opening", "Glascow coma scale motor response", "Glascow coma scale total",
        "Glascow coma scale verbal response", "Glucose", "Heart Rate", "Height", "Mean blood pressure",
        "Oxygen saturation", "Respiratory rate", "Systolic blood pressure", "Temperature", "Weight", "pH"]
HOURS = 48
GCS_TEXT = {  # text -> score when VALUENUM is empty (CareVue / MetaVision wordings)
    "spontaneously": 4, "to speech": 3, "to pain": 2, "oriented": 5, "confused": 4, "inappropriate words": 3,
    "incomprehensible sounds": 2, "no response-ett": 1, "et/trach": 1, "obeys commands": 6, "localizes pain": 5,
    "flex-withdraws": 4, "abnormal flexion": 3, "abnormal extension": 2, "no response": 1, "none": 1}


def read_filtered(path: Path, cols: dict, key: str, keep: set, max_rows: int = 0, key2: str = "",
                  keep2: set | None = None) -> pd.DataFrame:
    """Stream a .csv.gz with pyarrow, keep rows whose `key` is in `keep` (and `key2` in `keep2` if given)."""
    opts = pcsv.ConvertOptions(include_columns=list(cols), column_types=cols)
    r = pcsv.open_csv(path, read_options=pcsv.ReadOptions(block_size=64 << 20), convert_options=opts)
    keep_arr, parts, seen = pa.array(sorted(keep), pa.int64()), [], 0
    keep2_arr = pa.array(sorted(keep2), pa.int64()) if keep2 is not None else None
    for b in r:
        f = pc.is_in(b.column(key), value_set=keep_arr)
        if keep2_arr is not None:
            f = pc.and_(f, pc.is_in(b.column(key2), value_set=keep2_arr))
        parts.append(b.filter(pc.fill_null(f, False)))
        seen += b.num_rows
        if max_rows and seen >= max_rows:
            break
    print(f"  {path.name}: read {seen:,} rows, kept {sum(p.num_rows for p in parts):,}", flush=True)
    return pa.Table.from_batches(parts).to_pandas()


def clean(df: pd.DataFrame, var: str) -> pd.Series:
    """mimic3-benchmarks preprocessing.clean_* (numeric output, NaN if unusable)."""
    s = df.VALUE.fillna("").astype(str)
    v = df.VALUENUM.where(df.VALUENUM.notna(), pd.to_numeric(s.str.extract(r"^\s*(-?\d+\.?\d*)")[0], errors="coerce"))
    lab, uom = df.LABEL.fillna("").str.lower(), (df.VALUEUOM.fillna("") + " " + df.UNIT.fillna("")).str.lower()
    if var == "Capillary refill rate":
        v = pd.Series(np.where(s.str.contains("Abnormal"), 1.0, np.where(s.str.contains("Normal"), 0.0, np.nan)),
                      index=df.index)
    elif var in ("Systolic blood pressure", "Diastolic blood pressure"):
        bp = s.str.extract(r"(\d+\.?\d*)\s*/\s*(\d+\.?\d*)").astype(float)
        v = v.where(bp[0].isna(), bp[0] if var.startswith("Sys") else bp[1])
    elif var == "Fraction inspired oxygen":
        v = v.where(~((v > 1.0) & ~uom.str.contains("torr")), v / 100.0)
    elif var == "Oxygen saturation":
        v = v.where(~(v <= 1.0), v * 100.0)
    elif var == "Temperature":
        f = uom.str.contains(r"\bf\b|deg\. f|°f") | lab.str.contains(r"\bf\b|fahrenheit|deg f") | (v >= 79)
        v = v.where(~f, (v - 32.0) * 5.0 / 9.0)
    elif var == "Weight":
        v = v.where(~lab.str.contains("oz"), v / 16.0)
        v = v.where(~(lab.str.contains(r"oz|lb") | uom.str.contains(r"\blb")), v * 0.453592)
    elif var == "Height":
        v = v.where(~(lab.str.contains(r"\bin\b|inch") | uom.str.contains("inch")), v * 2.54)
    elif var.startswith("Glascow"):
        txt = s.str.lower().str.strip().map(lambda t: next((g for k, g in GCS_TEXT.items() if k in t), np.nan))
        v = v.where(v.notna(), txt)
    elif var in ("Glucose", "pH"):
        v = v.where(~s.str.contains(r"^\s*-|^\s*$") | df.VALUENUM.notna())
    return v.astype(float)


def ranges() -> pd.DataFrame:
    r = pd.read_csv(RES / "variable_ranges.csv").assign(key=lambda d: d.LEVEL2.str.lower()).drop_duplicates("key")
    return r.set_index("key")


def clean_ranged(ev: pd.DataFrame, rng: pd.DataFrame) -> pd.DataFrame:
    """Benchmark cleaning per variable, then variable_ranges: outlier -> NaN, clip to valid. Adds column V."""
    vals = []
    for var, g in ev.groupby("VAR"):
        v = clean(g, var)
        r = rng.loc[var.lower()]
        bad = (v < r["OUTLIER LOW"]) | (v > r["OUTLIER HIGH"])
        v = v.mask(bad).clip(r["VALID LOW"], r["VALID HIGH"])
        print(f"  {var:36s} events {len(g):>10,}  unparsed {v.isna().mean() - bad.mean():6.3f}  outlier "
              f"{bad.mean():6.3f}  median {v.median():8.2f}", flush=True)
        vals.append(g.assign(V=v)[["ICUSTAY_ID", "VAR", "CHARTTIME", "HOUR", "V"]])
    return pd.concat(vals).dropna(subset=["V"])


def finish(ev: pd.DataFrame, c: pd.DataFrame, name: str, out: Path, save: bool = True) -> None:
    """ev: ICUSTAY_ID, VAR, CHARTTIME (sortable), HOUR in [0, 48), V. c: cohort indexed by ICUSTAY_ID with AGE,
    GENDER (M/F), SUBJECT_ID (split group), HOSPITAL_EXPIRE_FLAG. Last value per (stay, var, hour) -> npz."""
    ev = ev[ev.ICUSTAY_ID.isin(c.index)]
    c = c.loc[sorted(set(ev.ICUSTAY_ID))]  # >= 1 observation in the window
    sid = {s: i for i, s in enumerate(c.index)}
    ev = ev.sort_values("CHARTTIME").groupby(["ICUSTAY_ID", "VAR", ev.HOUR.astype(int)]).V.last().reset_index()
    X = np.full((len(c), len(VARS), HOURS), np.nan, np.float32)
    X[ev.ICUSTAY_ID.map(sid).to_numpy(), ev.VAR.map(VARS.index).to_numpy(), ev.HOUR.to_numpy()] = ev.V.to_numpy()
    y = c.HOSPITAL_EXPIRE_FLAG.to_numpy().astype(int)
    first = lambda k: np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan  # noqa: E731
                                for row in X[:, VARS.index(k)]], np.float32)
    S = np.stack([c.AGE.to_numpy(np.float32), (c.GENDER == "M").to_numpy(np.float32),
                  first("Height"), first("Weight")], 1)

    from sklearn.model_selection import StratifiedGroupKFold
    splits, groups = {}, c.SUBJECT_ID.to_numpy()
    for k in range(1, 6):
        f = np.empty(len(y), int)
        for j, (_, te) in enumerate(StratifiedGroupKFold(10, shuffle=True, random_state=k).split(X[:, 0, 0], y, groups)):
            f[te] = j
        splits[f"s{k}_test"], splits[f"s{k}_val"], splits[f"s{k}_train"] = (np.where(f == 0)[0], np.where(f == 1)[0],
                                                                         np.where(f >= 2)[0])
    if save:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, X=X, y=y, static=S, variables=np.array(VARS),
                            static_names=np.array(["age", "male", "height", "weight"]), **splits)
    else:
        print("(test run, nothing saved)")
    obs = np.isfinite(X)
    print(f"{name}: X {X.shape} missing {1 - obs.mean():.3f}  mortality {y.mean():.3f} (n={len(y):,}, "
          f"deaths {y.sum():,})  patients {len(set(groups)):,}  static missing {np.isnan(S).mean(0).round(3).tolist()}")
    print("  observed per var (frac of stays with >=1):",
          {v[:12]: round(float(obs[:, i].any(1).mean()), 2) for i, v in enumerate(VARS)})
    print(f"  split1 train/val/test {[len(splits[f's1_{q}']) for q in ('train', 'val', 'test')]} "
          f"test mortality {y[splits['s1_test']].mean():.3f}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-chart-rows", type=int, default=0)
    args = p.parse_args()

    # ---- cohort
    icu = pd.read_csv(RAW / "ICUSTAYS.csv.gz", parse_dates=["INTIME", "OUTTIME"])
    adm = pd.read_csv(RAW / "ADMISSIONS.csv.gz", parse_dates=["DEATHTIME"])
    pat = pd.read_csv(RAW / "PATIENTS.csv.gz", parse_dates=["DOB"])
    c = icu.merge(adm[["HADM_ID", "DEATHTIME", "HOSPITAL_EXPIRE_FLAG"]], on="HADM_ID").merge(
        pat[["SUBJECT_ID", "GENDER", "DOB"]], on="SUBJECT_ID")
    n0 = len(c)
    yr = lambda t: t.dt.year + (t.dt.dayofyear - 1) / 365.25  # noqa: E731 (no ns overflow for shifted >89 DOB)
    c["AGE"] = (yr(c.INTIME) - yr(c.DOB)).clip(upper=90.0)
    c = c[c.INTIME.notna() & (c.AGE >= 18)]
    c = c.sort_values("INTIME").groupby("HADM_ID", as_index=False).first()  # first ICU stay of the admission
    c = c[(c.LOS >= HOURS / 24) & ~(c.DEATHTIME < c.INTIME + pd.Timedelta(hours=HOURS))]
    print(f"cohort: {n0:,} ICU stays -> {len(c):,} (adult, first stay/admission, LOS >= 48 h)", flush=True)
    c = c.set_index("ICUSTAY_ID")

    # ---- variable map
    m = pd.read_csv(RES / "itemid_to_variable_map.csv")
    m = m[(m.STATUS == "ready") & m.LEVEL2.isin(VARS)][["LEVEL2", "ITEMID", "MIMIC LABEL", "UNITNAME", "LINKSTO"]]
    m.columns = ["VAR", "ITEMID", "LABEL", "UNIT", "LINKSTO"]
    rng = ranges()

    # ---- events
    ch = m[m.LINKSTO == "chartevents"]
    ev_c = read_filtered(RAW / "CHARTEVENTS.csv.gz",
                         {"ICUSTAY_ID": pa.int64(), "ITEMID": pa.int64(), "CHARTTIME": pa.string(),
                          "VALUE": pa.string(), "VALUENUM": pa.float64(), "VALUEUOM": pa.string()},
                         "ITEMID", set(ch.ITEMID), args.max_chart_rows)
    ev_c = ev_c[ev_c.ICUSTAY_ID.isin(c.index)]
    lb = m[m.LINKSTO == "labevents"]
    ev_l = read_filtered(RAW / "LABEVENTS.csv.gz",
                         {"HADM_ID": pa.int64(), "ITEMID": pa.int64(), "CHARTTIME": pa.string(),
                          "VALUE": pa.string(), "VALUENUM": pa.float64(), "VALUEUOM": pa.string()},
                         "ITEMID", set(lb.ITEMID))
    h2s = c.reset_index().set_index("HADM_ID").ICUSTAY_ID
    ev_l = ev_l[ev_l.HADM_ID.isin(h2s.index)].assign(ICUSTAY_ID=lambda d: d.HADM_ID.map(h2s)).drop(columns="HADM_ID")
    ev = pd.concat([ev_c, ev_l], ignore_index=True).merge(m[["ITEMID", "VAR", "LABEL", "UNIT"]], on="ITEMID")
    ev["CHARTTIME"] = pd.to_datetime(ev.CHARTTIME)
    ev["HOUR"] = (ev.CHARTTIME - ev.ICUSTAY_ID.map(c.INTIME)) / pd.Timedelta(hours=1)
    ev = ev[(ev.HOUR >= 0) & (ev.HOUR < HOURS)]

    ev = clean_ranged(ev, rng)
    finish(ev, c, "MIMIC3", OUT, save=not args.max_chart_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
