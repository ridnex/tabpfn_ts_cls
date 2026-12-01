"""eICU exactly as IVP-VAE (jingge326/ivpvae 0325bef, preprocess/pre_eicu), as used by GSNF (arXiv 2605.10179).

    python scripts/ivpvae_eicu.py <work dir>

1. run_extraction.data_extraction_root with their eicu_utils (cohort: age 18-89, one unit stay per patient,
   hospital stay >= 48 h, unit stay >= 24 h, known discharge status; lab + nurseCharting; outlier removal).
   Only change: the three per-stay break-up loops (O(stays x rows): days) use one groupby instead; they write
   the same files (same rows, same sort, header-only file when a stay has no rows).
2. prepare_dataset.ipynb steps: 14 variables, 0 <= Time < 2880 min, >= 30 rows before and after 24 h,
   >= 10 variables observed; label = hospitaldischargestatus.
-> <work>/processed/eicu_data.csv, eicu_labels.csv. Prints aggregates only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("/ibex/user/zharkyy/third_party_src/ivpvae/preprocess/pre_eicu")
RAW = "/ibex/user/zharkyy/data/physionet/physionet.org/files/eicu-crd/2.0"
sys.path.insert(0, str(SRC))
import eicu_utils as eu  # noqa: E402


def break_up(df, output_path, stayid, fname, sort_col):
    groups = dict(tuple(df.groupby("patientunitstayid", sort=False)))
    for stay_id in stayid:
        dn = os.path.join(output_path, str(stay_id))
        os.makedirs(dn, exist_ok=True)
        groups.get(stay_id, df.iloc[:0]).sort_values(by=sort_col).to_csv(os.path.join(dn, fname), index=False)


eu.break_up_stays_by_unit_stay = lambda pats, out, stayid=None, verbose=1: break_up(
    pats, out, stayid, "pats.csv", "hospitaladmitoffset")
eu.break_up_lab_by_unit_stay = lambda lab, out, stayid=None, verbose=1: break_up(lab, out, stayid, "lab.csv", "itemoffset")
eu.break_up_stays_by_unit_stay_nc = lambda nc, out, stayid=None, verbose=1: break_up(nc, out, stayid, "nc.csv", "itemoffset")
import run_extraction  # noqa: E402  (uses eu.* at call time)


def prepare(work: Path) -> None:
    """preprocess/pre_eicu/prepare_dataset.ipynb (display cells dropped)."""
    proc = work / "processed"
    proc.mkdir(exist_ok=True)
    all_df = pd.read_csv(work / "extracted" / "all_data.csv").rename(
        columns={"patientunitstayid": "ID", "itemoffset": "Time"}).set_index("ID")
    var_to_consider = ["glucose", "Invasive BP Diastolic", "Invasive BP Systolic", "O2 Saturation", "Respiratory Rate",
                       "Motor", "Eyes", "MAP (mmHg)", "Heart Rate", "GCS Total", "Verbal", "pH", "FiO2", "Temperature (C)"]
    all_df = all_df[[c for c in all_df.columns if c in var_to_consider + ["Time"]]]
    all_df = all_df[(all_df["Time"] >= 0) & (all_df["Time"] < 2880)]
    ids_before = all_df.loc[all_df["Time"] < 1440].groupby("ID").size()
    ids_after = all_df.loc[all_df["Time"] > 1440].groupby("ID").size()
    df_var_num = all_df.iloc[:, 1:].notna().groupby("ID").apply(lambda x: x.sum(axis=0).gt(0).sum())
    ids_selected = (set(ids_before.loc[ids_before >= 30].index) & set(ids_after.loc[ids_after >= 30].index)
                    & set(df_var_num.loc[df_var_num >= 10].index))
    all_df = all_df.loc[all_df.index.isin(ids_selected)]
    label_dict = dict(zip(var_to_consider, ("Value_" + str(i) for i in range(len(var_to_consider)))))
    all_df = all_df.rename(label_dict, axis=1)
    df_value = all_df.iloc[:, 1:]
    arr_mask = (~np.isnan(df_value.values)).astype(float)
    df_mask = pd.DataFrame(arr_mask, columns=["Mask_" + s[6:] for s in df_value.columns], index=all_df.index)
    df_eicu_data = pd.concat([all_df.fillna(0), df_mask], axis=1)
    pat_df = pd.read_csv(os.path.join(RAW, "patient.csv.gz"))
    lab = pat_df[pat_df["hospitaldischargestatus"].isin(["Expired", "Alive"])][["patientunitstayid", "hospitaldischargestatus"]]
    lab["hospitaldischargestatus"] = lab["hospitaldischargestatus"].replace({"Expired": 1, "Alive": 0})
    lab = lab.rename(columns={"patientunitstayid": "ID", "hospitaldischargestatus": "labels"})
    lab = lab[lab["ID"].isin(df_eicu_data.index)]
    df_eicu_data = df_eicu_data[df_eicu_data.index.isin(lab["ID"])]
    df_eicu_data.to_csv(proc / "eicu_data.csv")
    lab.to_csv(proc / "eicu_labels.csv", index=False)
    print(f"eICU (IVP-VAE): {df_eicu_data.index.nunique():,} stays, {len(df_eicu_data):,} rows, "
          f"positive rate {lab['labels'].astype(int).mean():.4f}", flush=True)


def main() -> int:
    work = Path(sys.argv[1])
    ext = work / "extracted"
    if not (ext / "all_data.csv").exists():
        ext.mkdir(parents=True, exist_ok=True)
        run_extraction.data_extraction_root(type("A", (), {"eicu_dir": RAW, "output_dir": str(ext)})())
    prepare(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
