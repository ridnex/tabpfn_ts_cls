"""eICU-CRD v2.0 in-hospital mortality from the first 48 h, same construction as scripts/prep_mimic3.py.

    python scripts/prep_eicu.py [--max-rows N]

Cohort: adult (age >= 18, '> 89' = 90) first unit stay of each hospital stay (unitvisitnumber 1), unit LOS >= 48 h,
known hospital discharge status, not dead before 48 h, >= 1 observation in the window.
Label = hospitaldischargestatus == 'Expired'. Split group = uniquepid (patient).
Series: the same 17 variables (time = offset from unit admission):
  vitalPeriodic  heartrate, sao2, respiration, temperature, systemic systolic / diastolic / mean
  vitalAperiodic noninvasive systolic / diastolic / mean
  nurseCharting  heart rate, O2 saturation, respiratory rate, (non-)invasive BP S/D/M, MAP, temperature C/F,
                 GCS total / eyes / motor / verbal
  lab            glucose + bedside glucose, pH, FiO2, O2 Sat (%)
  respiratoryCharting  FiO2, FIO2 (%), Set Fraction of Inspired Oxygen (FIO2)
  patient        admission height / weight at hour 0
  (no capillary refill in eICU: that channel stays empty)
Same cleaning, ranges, 48 hourly bins (last value), static (age, sex, first height, first weight), 5 patient-level
StratifiedGroupKFold 80/10/10 splits. Prints aggregates only. -> data/eicu/eicu_ihm.npz (git-ignored)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_mimic3 import HOURS, ROOT, clean_ranged, finish, ranges  # noqa: E402

RAW = Path("/ibex/user/zharkyy/data/physionet/physionet.org/files/eicu-crd/2.0")
OUT = ROOT / "data" / "eicu" / "eicu_ihm.npz"
SBP, DBP, MBP = "Systolic blood pressure", "Diastolic blood pressure", "Mean blood pressure"
WIDE = {  # table -> (offset column, {column: variable})
    "vitalPeriodic": ("observationoffset", {"heartrate": "Heart Rate", "sao2": "Oxygen saturation",
                                            "respiration": "Respiratory rate", "temperature": "Temperature",
                                            "systemicsystolic": SBP, "systemicdiastolic": DBP, "systemicmean": MBP}),
    "vitalAperiodic": ("observationoffset", {"noninvasivesystolic": SBP, "noninvasivediastolic": DBP,
                                             "noninvasivemean": MBP}),
}
NURSE = {("Heart Rate", "Heart Rate"): "Heart Rate", ("O2 Saturation", "O2 Saturation"): "Oxygen saturation",
         ("Respiratory Rate", "Respiratory Rate"): "Respiratory rate",
         ("Non-Invasive BP", "Non-Invasive BP Systolic"): SBP, ("Non-Invasive BP", "Non-Invasive BP Diastolic"): DBP,
         ("Non-Invasive BP", "Non-Invasive BP Mean"): MBP, ("Invasive BP", "Invasive BP Systolic"): SBP,
         ("Invasive BP", "Invasive BP Diastolic"): DBP, ("Invasive BP", "Invasive BP Mean"): MBP,
         ("MAP (mmHg)", "Value"): MBP, ("Arterial Line MAP (mmHg)", "Value"): MBP,
         ("Temperature", "Temperature (C)"): "Temperature", ("Temperature", "Temperature (F)"): "Temperature",
         ("Glasgow coma score", "GCS Total"): "Glascow coma scale total",
         ("Glasgow coma score", "Eyes"): "Glascow coma scale eye opening",
         ("Glasgow coma score", "Motor"): "Glascow coma scale motor response",
         ("Glasgow coma score", "Verbal"): "Glascow coma scale verbal response",
         ("Eye Opening", "Value"): "Glascow coma scale eye opening",
         ("Motor Response", "Value"): "Glascow coma scale motor response",
         ("Verbal Response", "Value"): "Glascow coma scale verbal response"}
LAB = {"glucose": "Glucose", "bedside glucose": "Glucose", "pH": "pH", "FiO2": "Fraction inspired oxygen",
       "O2 Sat (%)": "Oxygen saturation"}
RESP = {"FiO2": "Fraction inspired oxygen", "FIO2 (%)": "Fraction inspired oxygen",
        "Set Fraction of Inspired Oxygen (FIO2)": "Fraction inspired oxygen"}


def stream(name: str, cols: dict, off: str, stays: pa.Array, max_rows: int, extra=None) -> pd.DataFrame:
    """Rows of a table for cohort stays with 0 <= offset < 48 h (and `extra(batch)` mask if given)."""
    r = pcsv.open_csv(RAW / f"{name}.csv.gz", read_options=pcsv.ReadOptions(block_size=64 << 20),
                      convert_options=pcsv.ConvertOptions(include_columns=list(cols), column_types=cols))
    parts, seen = [], 0
    for b in r:
        o = b.column(off)
        f = pc.and_(pc.is_in(b.column("patientunitstayid"), value_set=stays),
                    pc.and_(pc.greater_equal(o, 0), pc.less(o, HOURS * 60)))
        if extra is not None:
            f = pc.and_(f, extra(b))
        parts.append(b.filter(pc.fill_null(f, False)))
        seen += b.num_rows
        if max_rows and seen >= max_rows:
            break
    print(f"  {name}: read {seen:,} rows, kept {sum(p.num_rows for p in parts):,}", flush=True)
    return pa.Table.from_batches(parts).to_pandas()


def long(df: pd.DataFrame, off: str, var: str, value: str, label=None) -> pd.DataFrame:
    """-> ICUSTAY_ID, CHARTTIME (offset min), VAR, VALUE (str), VALUENUM, VALUEUOM, LABEL, UNIT."""
    s = df[value].astype(str)
    return pd.DataFrame({"ICUSTAY_ID": df.patientunitstayid.to_numpy(), "CHARTTIME": df[off].to_numpy(),
                         "VAR": df[var].to_numpy() if var in df else var, "VALUE": s.to_numpy(),
                         "VALUENUM": pd.to_numeric(s, errors="coerce").to_numpy(), "VALUEUOM": "",
                         "LABEL": (df[label].astype(str).to_numpy() if label else ""), "UNIT": ""})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-rows", type=int, default=0, help="> 0: quick test on the first N rows of each big table")
    args = p.parse_args()

    pt = pd.read_csv(RAW / "patient.csv.gz")
    n0 = len(pt)
    pt["AGE"] = pd.to_numeric(pt.age.replace("> 89", "90"), errors="coerce")
    c = pt[(pt.unitvisitnumber == 1) & (pt.AGE >= 18) & (pt.unitdischargeoffset >= HOURS * 60)
           & pt.hospitaldischargestatus.isin(["Alive", "Expired"])
           & ~((pt.hospitaldischargestatus == "Expired") & (pt.hospitaldischargeoffset < HOURS * 60))].copy()
    c["HOSPITAL_EXPIRE_FLAG"] = (c.hospitaldischargestatus == "Expired").astype(int)
    c["GENDER"] = c.gender.map({"Male": "M", "Female": "F"}).fillna("U")
    c = c.rename(columns={"patientunitstayid": "ICUSTAY_ID", "uniquepid": "SUBJECT_ID"}).set_index("ICUSTAY_ID")
    c = c[~c.index.duplicated()]
    print(f"cohort: {n0:,} unit stays -> {len(c):,} (adult, first unit stay/hospital stay, LOS >= 48 h, known outcome)",
          flush=True)
    stays = pa.array(sorted(c.index), pa.int64())
    i64, f64, st = pa.int64(), pa.float64(), pa.string()

    evs = []
    for tab, (off, cm) in WIDE.items():
        d = stream(tab, {"patientunitstayid": i64, off: i64, **{k: f64 for k in cm}}, off, stays, args.max_rows)
        for col, var in cm.items():
            x = d[d[col].notna()]
            evs.append(long(x.assign(VAR=var), off, "VAR", col))
    nc = ["nursingchartcelltypevallabel", "nursingchartcelltypevalname"]
    keep = pa.array(sorted({f"{a}|{b}" for a, b in NURSE}))
    d = stream("nurseCharting", {"patientunitstayid": i64, "nursingchartoffset": i64, nc[0]: st, nc[1]: st,
                                 "nursingchartvalue": st}, "nursingchartoffset", stays, args.max_rows,
               lambda b: pc.is_in(pc.binary_join_element_wise(b.column(nc[0]), b.column(nc[1]), "|"), value_set=keep))
    d["VAR"] = [NURSE[(a, b)] for a, b in zip(d[nc[0]], d[nc[1]])]
    evs.append(long(d, "nursingchartoffset", "VAR", "nursingchartvalue", label=nc[1]))
    d = stream("lab", {"patientunitstayid": i64, "labresultoffset": i64, "labname": st, "labresult": f64}, "labresultoffset",
               stays, args.max_rows, lambda b: pc.is_in(b.column("labname"), value_set=pa.array(list(LAB))))
    evs.append(long(d.assign(VAR=d.labname.map(LAB)), "labresultoffset", "VAR", "labresult", label="labname"))
    d = stream("respiratoryCharting", {"patientunitstayid": i64, "respchartoffset": i64, "respchartvaluelabel": st,
                                       "respchartvalue": st}, "respchartoffset", stays, args.max_rows,
               lambda b: pc.is_in(b.column("respchartvaluelabel"), value_set=pa.array(list(RESP))))
    evs.append(long(d.assign(VAR=d.respchartvaluelabel.map(RESP)), "respchartoffset", "VAR", "respchartvalue",
                    label="respchartvaluelabel"))
    for col, var in (("admissionheight", "Height"), ("admissionweight", "Weight")):
        x = c[[col]].dropna().reset_index().rename(columns={"ICUSTAY_ID": "patientunitstayid"}).assign(off=0)
        evs.append(long(x.assign(VAR=var), "off", "VAR", col))

    ev = pd.concat(evs, ignore_index=True)
    ev["VALUENUM"] = ev.VALUENUM.astype(float)
    ev["HOUR"] = ev.CHARTTIME / 60.0
    ev = clean_ranged(ev, ranges())
    finish(ev, c, "eICU", OUT, save=not args.max_rows)
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())
