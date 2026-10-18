"""PYRREGULAR summary: our runs (results/pyr/<method>.csv) vs the 12 published classifiers
(macro-F1, Table 8 of arXiv 2505.06047, mean of 3 runs where applicable).

    python scripts/pyr_report.py            # per-dataset table + mean F1 / avg rank / wins

Average rank: per dataset over all methods; a published method with no result ("-",
memory / time limit) gets the worst rank. Mean F1 is over datasets where the method has a value.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OURS = {"flat": "Flat TabPFN-3", "rocketpfn": "RocketPFN", "rocketpfn_nonorm": "RocketPFN no-norm",
        "stage0": "Ours 4stats", "stage0_2stats": "Ours 2stats",
        "stage0_b512": "Ours b512 4stats", "stage0_b512_2stats": "Ours b512 2stats"}
PUB = ["BORF", "BRITS", "GRU-D", "KNN", "LGBM", "NCDE", "RAINDROP", "RIFC", "ROCKET", "SAITS",
       "SVM", "TIMESNET"]
_ = None
TABLE8 = {  # dataset: F1 per PUB column
    "Abf": [.17, .33, .28, .31, .17, .41, .27, .17, .17, .30, .32, .31],
    "Animals": [.80, .65, .68, .80, .80, .43, .64, .88, .90, .59, .07, .61],
    "AsphaltObstaclesCoordinates": [.82, .30, .31, .64, .68, .51, .66, .68, .80, .75, .02, .62],
    "AsphaltPavementTypeCoordinates": [.91, .78, .49, .34, .80, .69, .77, .88, .96, .84, .05, .86],
    "AsphaltRegularityCoordinates": [.95, .99, .63, .36, .95, .81, .97, .77, .99, .99, .10, .99],
    "CharacterTrajectories": [.94, .96, .64, .98, .95, .87, .97, .94, .98, .94, .68, .95],
    "DodgerLoopDay": [.51, .52, .46, .44, .52, .29, .45, .49, .54, .43, .23, .20],
    "DodgerLoopGame": [.34, .72, .71, .90, .34, .51, .60, .34, .34, .57, .85, .42],
    "DodgerLoopWeekend": [.42, .93, .63, .97, .42, .80, .78, .42, .42, .96, .96, .63],
    "GestureMidAirD1": [.58, .47, .24, .33, .57, .23, .46, .49, .66, .41, .04, .50],
    "GestureMidAirD2": [.50, .32, .40, .26, .39, .20, .30, .36, .57, .24, .13, .45],
    "GestureMidAirD3": [.34, .22, .06, .14, .25, .17, .31, .26, .48, .27, .01, .32],
    "GesturePebbleZ1": [.88, .27, .23, .75, .78, .32, .81, .80, .89, .75, .16, .73],
    "GesturePebbleZ2": [.79, .31, .56, .74, .73, .35, .63, .76, .85, .54, .43, .58],
    "GeolifeSupervised": [.41, _, _, _, .13, .52, _, .07, .31, _, _, _],
    "AllGestureWiimoteX": [.55, .09, .11, .65, .50, .13, .44, .47, .70, .33, .11, .44],
    "AllGestureWiimoteY": [.64, .18, .13, .65, .55, .26, .46, .49, .70, .43, .13, .44],
    "AllGestureWiimoteZ": [.58, .17, .10, .62, .48, .11, .33, .44, .69, .19, .06, .33],
    "InsectWingbeat": [.48, .65, .61, _, .71, .10, .02, .39, .53, .13, .02, .60],
    "JapaneseVowels": [.71, .96, .96, .96, .93, .57, .94, .89, .94, .96, .47, .97],
    "Ldfpa": [.73, .28, .21, .02, .53, .44, .33, .32, .02, .26, .02, .27],
    "Mimic3": [.27, .42, .35, .35, .41, .34, .36, .56, .35, .46, .35, .42],
    "MelbournePedestrian": [.85, .92, .92, .88, .96, .63, .74, .90, .94, .67, .44, .93],
    "Physionet2012": [.51, .46, .61, .12, .55, .49, .56, .63, .47, .55, .46, .56],
    "Physionet2019": [.71, .49, .55, _, .75, _, .69, .66, .71, .72, .05, .71],
    "Pamap2": [.53, _, _, _, .33, _, _, .37, .66, _, _, _],
    "Garment": [.40, .78, .78, .78, .40, .57, .48, .40, .40, .65, .40, .43],
    "PickupGestureWiimoteZ": [.46, .34, .26, .61, .54, .30, .46, .60, .73, .65, .16, .57],
    "PLAID": [.87, .36, .20, .64, .71, .28, .53, .47, .85, .39, .20, .45],
    "SpokenArabicDigits": [.98, .99, .99, .97, .97, .74, .98, .65, .98, .95, .62, .99],
    "Seabirds": [.47, .48, .49, .38, .42, .33, .40, .82, .80, .27, .26, .24],
    "ShakeGestureWiimoteZ": [.75, .34, .38, .77, .65, .12, .46, .75, .88, .57, .13, .49],
    "Taxi": [.42, .23, .23, _, .77, .33, .25, .38, .57, .25, _, .25],
    "Vehicles": [.97, .50, .60, .88, .94, .63, .65, .90, .94, .62, .40, .59],
}


def load_ours() -> dict[str, dict[str, float]]:
    out = {}
    for key in OURS:
        f = ROOT / "results" / "pyr" / f"{key}.csv"
        if f.exists():
            out[key] = {r["dataset"]: float(r["f1_macro"])
                        for r in csv.DictReader(open(f)) if r["status"] == "ok"}
    return out


def main() -> None:
    ours = load_ours()
    # Datasets every one of our methods finished.
    ds = sorted(d for d in TABLE8 if all(d in v for v in ours.values()))
    cols = [OURS[k] for k in ours] + PUB
    F = np.full((len(ds), len(cols)), np.nan)
    for i, d in enumerate(ds):
        F[i, :len(ours)] = [round(ours[k][d], 2) for k in ours]  # same precision as Table 8
        F[i, len(ours):] = [np.nan if v is None else v for v in TABLE8[d]]
    # Rank per dataset (1 = best, ties averaged); missing = worst.
    R = np.zeros_like(F)
    for i in range(len(ds)):
        v = np.where(np.isnan(F[i]), -1.0, F[i])
        for j in range(len(cols)):
            R[i, j] = 1 + (v > v[j]).sum() + 0.5 * ((v == v[j]).sum() - 1)

    print(f"# PYRREGULAR macro-F1, {len(ds)} datasets\n")
    print("| dataset | " + " | ".join(cols) + " |")
    print("|" + "---|" * (len(cols) + 1))
    for i, d in enumerate(ds):
        best = np.nanmax(F[i])
        cells = ["-" if np.isnan(x) else (f"**{x:.2f}**" if x == best else f"{x:.2f}") for x in F[i]]
        print(f"| {d} | " + " | ".join(cells) + " |")

    print("\n| method | mean F1 | n | avg rank |\n|---|---|---|---|")
    order = np.argsort(R.mean(0))
    for j in order:
        ok = ~np.isnan(F[:, j])
        print(f"| {cols[j]} | {F[ok, j].mean():.3f} | {ok.sum()} | {R[:, j].mean():.2f} |")

    for ref in ["Ours 2stats", "Ours 4stats", "RocketPFN no-norm"]:
        if ref not in cols:
            continue
        a = F[:, cols.index(ref)]
        print(f"\n{ref} W/T/L vs: " + ", ".join(
            f"{c} {int((a > F[:, j]).sum())}/{int((a == F[:, j]).sum())}/{int((a < F[:, j]).sum())}"
            for j, c in enumerate(cols) if c != ref))


if __name__ == "__main__":
    main()
