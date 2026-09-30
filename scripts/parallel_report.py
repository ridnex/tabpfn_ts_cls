"""Report outcomes; paired comparisons use identical successful resamples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_results(directory):
    latest, failures = {}, []
    for path in sorted(directory.glob("resample_*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = row["dataset"], int(row["resample"])
                if row.get("accuracy"):
                    latest[key] = row
                else:
                    failures.append(row)
    return latest, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--datasets", default="/ibex/user/zharkyy/TabPFN/configs/ucr92.json")
    args = parser.parse_args()
    root = Path(args.root)
    datasets = [e["name"] for e in json.loads(Path(args.datasets).read_text())["datasets"]]
    assert len(datasets) == 92
    expected = {(d, r) for d in datasets for r in range(30)}
    models, summary, all_failures = {}, {}, []
    for tag in ("baseline", "B"):
        results, failures = read_results(root / f"parallel_{tag}")
        models[tag] = results
        per_dataset = {}
        for (dataset, resample), row in results.items():
            assert (dataset, resample) in expected
            per_dataset.setdefault(dataset, []).append(row)
        def mean(field):
            return (float(np.mean([np.mean([float(r[field]) for r in rows])
                                   for rows in per_dataset.values()])) if per_dataset else None)
        summary[tag] = {"successful_pairs": len(results), "expected_pairs": len(expected),
                        "complete_datasets": sum(len(rows) == 30 for rows in per_dataset.values()),
                        "mean_accuracy": mean("accuracy"),
                        "mean_balanced_accuracy": mean("balanced_accuracy"),
                        "total_runtime_s": sum(float(r["total_time"]) for r in results.values()),
                        "prediction_runtime_s": sum(float(r["predict_time"]) for r in results.values()),
                        "failure_attempts": len(failures), "missing_pairs": len(expected - results.keys()),
                        "temporal_gates": sorted({r.get("temporal_gates", "[]") for r in results.values()}),
                        "missing": sorted(expected - results.keys())}
        all_failures.extend({"model": tag, **r} for r in failures)
    paired = []
    for left, right in (("B", "baseline"),):
        common = models[left].keys() & models[right].keys()
        for dataset in datasets:
            keys = sorted(k for k in common if k[0] == dataset)
            if not keys:
                continue
            row = {"comparison": f"{left}-{right}", "dataset": dataset, "paired_resamples": len(keys)}
            for metric in ("accuracy", "balanced_accuracy"):
                row[f"delta_{metric}"] = float(np.mean([float(models[left][k][metric]) -
                                                        float(models[right][k][metric]) for k in keys]))
            paired.append(row)
    out = root / "parallel_report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "failures.json").write_text(json.dumps(all_failures, indent=2))
    with (out / "paired_differences.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["comparison", "dataset", "paired_resamples", "delta_accuracy", "delta_balanced_accuracy"])
        writer.writeheader()
        writer.writerows(paired)
    print(json.dumps({k: {f: v for f, v in m.items() if f != "missing"} for k, m in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
