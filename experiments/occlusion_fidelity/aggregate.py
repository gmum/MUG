"""Aggregate results"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import CLASSIFICATION_DATASETS, DATASET_LABELS, REGRESSION_DATASETS
from src.config import ROOT

from .metrics import METRICS


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    tasks = {"Regression": REGRESSION_DATASETS, "Classification": CLASSIFICATION_DATASETS}
    labels = [DATASET_LABELS[dataset] for datasets in tasks.values() for dataset in datasets]
    frame = frame.loc[frame["Attribution"].eq("MUG") & frame["Dataset"].isin(labels)]
    expected = pd.MultiIndex.from_product([labels, range(5)], names=["Dataset", "Seed"])
    coverage = frame.set_index(["Dataset", "Seed"]).index
    if coverage.has_duplicates or set(coverage) != set(expected):
        raise ValueError("Table 1 requires exactly one MUG row per dataset and seed (six datasets, seeds 0–4)")
    if not np.isfinite(frame[list(METRICS)].to_numpy(dtype=float)).all():
        raise ValueError("The seed metrics must be finite")
    if "Complete test set" in frame and not frame["Complete test set"].eq(True).all():
        raise ValueError("Table 1 requires evaluations of the complete test splits")
    if "Num samples" in frame and not frame["Num samples"].eq(800).all():
        raise ValueError("Table 1 requires 800 MC-dropout samples")
    if "MC batch size" in frame and frame["MC batch size"].nunique(dropna=False) != 1:
        raise ValueError("Use the same MC batch size for each evaluation")

    rows = []
    for task, datasets in tasks.items():
        task_labels = [DATASET_LABELS[name] for name in datasets]
        selected = frame.loc[frame["Dataset"].isin(task_labels)]
        seed_means = selected.groupby("Seed")[list(METRICS)].mean()
        seed_means["DirectionalWinRate"] *= 100
        for metric, values in seed_means.items():
            rows.append({
                "Attribution": "MUG",
                "Task": task,
                "Metric": "Selectivity rate (%)" if metric == "DirectionalWinRate" else metric,
                "Mean": values.mean(),
                "SD": values.std(ddof=1),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "occlusion_fidelity")
    parser.add_argument("--per-seed", type=Path, help="Read a combined archived per-seed CSV")
    args = parser.parse_args()
    if args.per_seed is not None:
        frame = pd.read_csv(args.per_seed)
    else:
        paths = sorted((args.run_root / "parts").glob("*.csv"))
        if not paths:
            parser.error(f"No per-seed CSV files found in {args.run_root / 'parts'}")
        frame = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    summary = summarize(frame)
    args.run_root.mkdir(parents=True, exist_ok=True)
    output = args.run_root / "table1_mug.csv"
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
