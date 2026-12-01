"""MIMIC-IV exactly as IVP-VAE (jingge326/ivpvae 0325bef, preprocess/pre_mimic4; adapted from Neural Flow),
as used by GSNF (arXiv 2605.10179): 96 variables (38 labs, inputs, outputs, 12 prescriptions), ID = hadm_id.

    python scripts/ivpvae_mimic4.py <work dir> <MIMIC-IV root> [step ...]

The notebooks (converted verbatim to scripts/ivpvae_m4/*.py) are run in order with only these edits:
  - project root = <work dir> (data/original/mimic4 and data/mimic4/raw link to the MIMIC-IV root; for v2+/v3 the
    old core/ tables (admissions, patients) are linked from hosp/)
  - pandas 2: DataFrame.append -> pd.concat; plotting (.hist) dropped
  - admissions_processed.csv written to processed/tables/ (where the next notebooks read it)
  - datamerging: the save of mimic4_full_dataset.csv (indexed by ID) that the notebook reads back is restored
Prints aggregates only. -> <work>/data/mimic4/processed/mimic4_full_dataset.csv, mortality_labels.csv
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "ivpvae_m4"
STEPS = ["admissions", "inputevents", "outputs", "labevents", "prescriptions", "datamerging", "mortality_label"]
PATCH = {
    "admissions": [("path_processed + '/admissions_processed.csv'", "path_processed + '/tables/admissions_processed.csv'"),
                   ("    os.mkdir(path_processed)", "    os.mkdir(path_processed)\nos.makedirs(path_processed + '/tables', exist_ok=True)")],
    "labevents": [("df = pd.DataFrame()\nfor chunk in", "_parts = []\nfor chunk in"),
                  ("    df = df.append(chunk[['subject_id','hadm_id','charttime','valuenum','itemid']])",
                   "    _parts.append(chunk[['subject_id','hadm_id','charttime','valuenum','itemid']])\ndf = pd.concat(_parts)")],
    "inputevents": [("df_new1.append([df_temp2,df_new3,df_temp4], sort=True)",
                     "pd.concat([df_new1,df_temp2,df_new3,df_temp4], sort=True)")],
    "prescriptions": [("presc2=presc3.append(range_df)", "presc2=pd.concat([presc3, range_df])")],
    "datamerging": [("complete_df = pd.read_csv(path_m4/'processed/mimic4_full_dataset.csv', index_col=0)",
                     "complete_df.set_index('ID').to_csv(path_m4/'processed/mimic4_full_dataset.csv')\n"
                     "complete_df = pd.read_csv(path_m4/'processed/mimic4_full_dataset.csv', index_col=0)")],
}


def setup(work: Path, raw: Path) -> None:
    orig = work / "data" / "original" / "mimic4"
    orig.mkdir(parents=True, exist_ok=True)
    for sub in ("hosp", "icu"):
        if not (orig / sub).exists():
            (orig / sub).symlink_to(raw / sub)
    core = orig / "core"
    if not core.exists():
        if (raw / "core").exists():  # v1.0 layout
            core.symlink_to(raw / "core")
        else:  # v2+: admissions / patients moved to hosp/
            core.mkdir()
            for t in ("admissions", "patients"):
                (core / f"{t}.csv.gz").symlink_to(raw / "hosp" / f"{t}.csv.gz")
    m4 = work / "data" / "mimic4"
    (m4 / "processed" / "tables").mkdir(parents=True, exist_ok=True)
    if not (m4 / "raw").exists():
        (m4 / "raw").symlink_to(orig)


def source(step: str) -> str:
    s = (HERE / f"{step}.py").read_text()
    s = s.replace("str(pathlib.Path(os.getcwd()).parents[1])", "os.environ['IVP_ROOT']")
    s = s.replace("pathlib.Path(os.getcwd()).parents[1]", "pathlib.Path(os.environ['IVP_ROOT'])")
    s = s.replace("Path(os.getcwd()).parents[1]", "Path(os.environ['IVP_ROOT'])")
    s = "\n".join(line for line in s.split("\n") if ".hist(" not in line)
    for old, new in PATCH.get(step, []):
        assert s.count(old) == 1, (step, old)
        s = s.replace(old, new)
    return s


def main() -> int:
    work, raw = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    steps = sys.argv[3:] or STEPS
    setup(work, raw)
    os.environ["IVP_ROOT"] = str(work)
    import matplotlib
    matplotlib.use("Agg")
    for step in steps:
        print(f"===== {step}", flush=True)
        code = source(step)
        # bare expressions (notebook display cells) are harmless; patient-level .head() output is suppressed
        code = re.sub(r"^(\w[\w\.\[\]'\"]*\.(head|tail)\(\d*\))\s*$", r"pass  # \1", code, flags=re.M)
        exec(compile(code, str(HERE / f"{step}.py"), "exec"), {"__name__": "__main__"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
