"""Summarize completed motif-withholding cells across model seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results" / "motif_withholding"
COMPARISONS = (
    ("motif_withheld_minus_full", "motif_withheld", "full"),
    ("random_control_minus_full", "random_control", "full"),
    ("motif_withheld_minus_random_control", "motif_withheld", "random_control"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def _cells(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("*/*/model_*/manifest.json"))


def _mean_std(frame: pd.DataFrame, keys: list[str], values: list[str]) -> pd.DataFrame:
    rows = []
    for group_keys, group in frame.groupby(keys, sort=False):
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        row = dict(zip(keys, group_keys))
        row["models"] = group.model_index.nunique()
        for column in values:
            row[column] = group[column].mean()
            row[f"{column}_std"] = group[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def _uncertainty_by_model(frame: pd.DataFrame) -> pd.DataFrame:
    positive = frame[frame.motif_atom_count > 0]
    index = ["motif", "dataset", "model_index", "model_seed", "test_index"]
    pivots = {
        metric: positive.pivot(index=index, columns="condition", values=metric)
        for metric in ("variance", "predictive_std")
    }
    rows = []
    for name, left, right in COMPARISONS:
        joined = pivots["variance"][[left, right]].dropna()
        groups = joined.groupby(level=index[:-1], sort=False)
        for keys, indices in groups.groups.items():
            row = dict(zip(index[:-1], keys))
            row["comparison"] = name
            row["molecules"] = len(indices)
            for metric, pivot in pivots.items():
                values = pivot.loc[indices, left] - pivot.loc[indices, right]
                row[f"mean_{metric}_difference"] = values.mean()
                row[f"median_{metric}_difference"] = values.median()
                row[f"fraction_{metric}_positive"] = (values > 0).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(results_dir: Path, output_dir: Path) -> dict[str, Path]:
    manifests = _cells(results_dir)
    if not manifests:
        raise FileNotFoundError(f"No completed cells under {results_dir}")

    performances = []
    uncertainties = []
    localizations = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cell_dir = manifest_path.parent
        metadata = {
            "motif": manifest["motif"]["code"],
            "dataset": manifest["dataset"],
            "model_index": int(manifest["model_index"]),
            "model_seed": int(manifest["model_seed"]),
        }
        performance = pd.read_csv(cell_dir / "performance.csv")
        for key, value in metadata.items():
            performance[key] = value
        performances.append(performance)
        uncertainties.append(pd.read_csv(cell_dir / "molecule_uncertainty.csv"))
        localization_path = cell_dir / "molecule_distance_statistics.csv"
        if localization_path.exists():
            localizations.append(pd.read_csv(localization_path))

    performance = pd.concat(performances, ignore_index=True)
    uncertainty = pd.concat(uncertainties, ignore_index=True)
    uncertainty_by_model = _uncertainty_by_model(uncertainty)
    uncertainty_values = [
        column
        for column in uncertainty_by_model.columns
        if column.startswith("mean_") or column.startswith("fraction_")
    ]
    uncertainty_summary = _mean_std(
        uncertainty_by_model,
        ["motif", "dataset", "comparison"],
        uncertainty_values,
    )
    performance_summary = _mean_std(
        performance,
        ["motif", "dataset", "condition", "evaluation_subset", "metric"],
        ["value"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "performance": output_dir / "performance_summary.csv",
        "uncertainty_by_model": output_dir / "uncertainty_by_model.csv",
        "uncertainty": output_dir / "uncertainty_summary.csv",
    }
    performance_summary.to_csv(paths["performance"], index=False)
    uncertainty_by_model.to_csv(paths["uncertainty_by_model"], index=False)
    uncertainty_summary.to_csv(paths["uncertainty"], index=False)

    if localizations:
        localization = pd.concat(localizations, ignore_index=True)
        localization_by_model = (
            localization.groupby(
                [
                    "motif",
                    "dataset",
                    "model_index",
                    "model_seed",
                    "condition",
                    "distance_kind",
                    "radius",
                    "radius_order",
                ],
                sort=False,
                as_index=False,
            )
            .agg(
                molecules=("test_index", "nunique"),
                mean_absolute_share=("absolute_share", "mean"),
                mean_equal_share=("equal_share", "mean"),
                mean_enrichment=("absolute_share_enrichment", "mean"),
            )
        )
        localization_summary = _mean_std(
            localization_by_model,
            ["motif", "dataset", "condition", "distance_kind", "radius", "radius_order"],
            ["mean_absolute_share", "mean_equal_share", "mean_enrichment"],
        )
        paths["localization_by_model"] = output_dir / "localization_by_model.csv"
        paths["localization"] = output_dir / "localization_summary.csv"
        localization_by_model.to_csv(paths["localization_by_model"], index=False)
        localization_summary.to_csv(paths["localization"], index=False)

    for name, path in paths.items():
        print(f"Wrote {name}: {path}")
    return paths


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else results_dir / "summary"
    )
    summarize(results_dir, output_dir)


if __name__ == "__main__":
    main()

