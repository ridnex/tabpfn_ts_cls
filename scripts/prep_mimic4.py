"""MIMIC-IV v3.1 in-hospital mortality from the first 48 h, same construction as scripts/prep_mimic3.py.

    python scripts/prep_mimic4.py [--max-chart-rows N]

Cohort: adult (anchor_age + intime year - anchor_year >= 18) first ICU stay of each admission, ICU LOS >= 48 h,
not dead before 48 h, >= 1 observation in the window. Label = admissions.hospital_expire_flag.
Series: the same 17 mimic3-benchmarks variables; MIMIC-IV ICU charting is MetaVision, so the benchmark map's
MetaVision itemids (>= 220000) are used (+ capillary refill 223951 / 224308, not in the map) and its lab itemids
(hosp.labevents, same ids). GCS total has no MetaVision item: eye + motor + verbal at the same charttime.
Same cleaning, ranges, 48 hourly bins (last value), static (age, sex, first height, first weight), 5 patient
-level StratifiedGroupKFold 80/10/10 splits. Prints aggregates only. -> data/mimic4/mimic4_ihm.npz (git-ignored)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_mimic3 import HOURS, RES, ROOT, VARS, clean_ranged, finish, ranges, read_filtered  # noqa: E402

RAW = Path("/ibex/user/zharkyy/data/physionet/physionet.org/files/mimiciv/3.1")
OUT = ROOT / "data" / "mimic4" / "mimic4_ihm.npz"
GCS3 = ["Glascow coma scale eye opening", "Glascow coma scale motor response", "Glascow coma scale verbal response"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-chart-rows", type=int, default=0)
    args = p.parse_args()

    icu = pd.read_csv(RAW / "icu" / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    adm = pd.read_csv(RAW / "hosp" / "admissions.csv.gz", parse_dates=["deathtime"])
    pat = pd.read_csv(RAW / "hosp" / "patients.csv.gz")
    c = icu.merge(adm[["hadm_id", "deathtime", "hospital_expire_flag"]], on="hadm_id").merge(
        pat[["subject_id", "gender", "anchor_age", "anchor_year"]], on="subject_id")
    n0 = len(c)
    c["AGE"] = (c.anchor_age + c.intime.dt.year - c.anchor_year).clip(upper=90).astype(float)
    c = c[c.intime.notna() & (c.AGE >= 18)]
    c = c.sort_values("intime").groupby("hadm_id", as_index=False).first()
    c = c[(c.los >= HOURS / 24) & ~(c.deathtime < c.intime + pd.Timedelta(hours=HOURS))]
    c = c.rename(columns={"stay_id": "ICUSTAY_ID", "subject_id": "SUBJECT_ID", "hadm_id": "HADM_ID",
                          "intime": "INTIME", "gender": "GENDER", "hospital_expire_flag": "HOSPITAL_EXPIRE_FLAG"})
    print(f"cohort: {n0:,} ICU stays -> {len(c):,} (adult, first stay/admission, LOS >= 48 h)", flush=True)
    c = c.set_index("ICUSTAY_ID")

    m = pd.read_csv(RES / "itemid_to_variable_map.csv")
    m = m[(m.STATUS == "ready") & m.LEVEL2.isin(VARS)][["LEVEL2", "ITEMID", "MIMIC LABEL", "UNITNAME", "LINKSTO"]]
    m.columns = ["VAR", "ITEMID", "LABEL", "UNIT", "LINKSTO"]
    m = m[(m.LINKSTO == "labevents") | (m.ITEMID >= 220000)]
    m = pd.concat([m, pd.DataFrame({"VAR": "Capillary refill rate", "ITEMID": [223951, 224308],
                                    "LABEL": ["Capillary Refill R", "Capillary Refill L"], "UNIT": "",
                                    "LINKSTO": "chartevents"})], ignore_index=True)

    cols = {"ITEMID": pa.int64(), "CHARTTIME": pa.string(), "VALUE": pa.string(), "VALUENUM": pa.float64(),
            "VALUEUOM": pa.string()}
    lower = lambda d: {k.lower(): v for k, v in d.items()}  # noqa: E731
    ev_c = read_filtered(RAW / "icu" / "chartevents.csv.gz", lower({"STAY_ID": pa.int64(), **cols}), "itemid",
                         set(m[m.LINKSTO == "chartevents"].ITEMID), args.max_chart_rows, "stay_id", set(c.index))
    ev_c.columns = [x.upper() for x in ev_c.columns]
    ev_c = ev_c.rename(columns={"STAY_ID": "ICUSTAY_ID"})
    ev_l = read_filtered(RAW / "hosp" / "labevents.csv.gz", lower({"HADM_ID": pa.int64(), **cols}), "itemid",
                         set(m[m.LINKSTO == "labevents"].ITEMID), 0, "hadm_id", set(c.HADM_ID))
    ev_l.columns = [x.upper() for x in ev_l.columns]
    h2s = c.reset_index().set_index("HADM_ID").ICUSTAY_ID
    ev_l = ev_l.assign(ICUSTAY_ID=lambda d: d.HADM_ID.map(h2s)).drop(columns="HADM_ID")
    ev = pd.concat([ev_c, ev_l], ignore_index=True).merge(m[["ITEMID", "VAR", "LABEL", "UNIT"]], on="ITEMID")
    ev["CHARTTIME"] = pd.to_datetime(ev.CHARTTIME)
    ev["HOUR"] = (ev.CHARTTIME - ev.ICUSTAY_ID.map(c.INTIME)) / pd.Timedelta(hours=1)
    ev = ev[(ev.HOUR >= 0) & (ev.HOUR < HOURS)]
    ev = clean_ranged(ev, ranges())

    g = ev[ev.VAR.isin(GCS3)].pivot_table(index=["ICUSTAY_ID", "CHARTTIME", "HOUR"], columns="VAR", values="V",
                                          aggfunc="last").dropna()
    tot = g.sum(1).rename("V").reset_index().assign(VAR="Glascow coma scale total")
    print(f"  GCS total from eye + motor + verbal: {len(tot):,} events", flush=True)
    ev = pd.concat([ev, tot[ev.columns]], ignore_index=True)
    finish(ev, c, "MIMIC4", OUT, save=not args.max_chart_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
