"""Download TDC datasets and generate graph files.
"""

import argparse
import json
import tempfile
from pathlib import Path

from tdc.single_pred import ADME, HTS, Tox

from src.config import DEFAULT_CONFIG, dataset_dir, load_configs
from src.data.data_utils import save_transformed_data
from src.data.standardization import standardize_tdc_dataset_largest_fragment


PAPER_DATASETS = [
    "Caco2_Wang",
    "Lipophilicity_AstraZeneca",
    "Solubility_AqSolDB",
    "BBB_Martins",
    "Tox21",
    "CYP3A4_Veith",
]
ADME_DATASETS = {
    "Caco2_Wang",
    "Lipophilicity_AstraZeneca",
    "Solubility_AqSolDB",
    "BBB_Martins",
    "CYP3A4_Veith",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=PAPER_DATASETS,
        help="TDC dataset names to generate. Defaults to the six paper datasets.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed used by TDC for random and scaffold splits.",
    )
    parser.add_argument(
        "--keep-largest-fragment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Strip known salts, keep the largest fragment, canonicalize, and "
            "deduplicate parent structures before creating either split (enabled by default)."
        ),
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help=(
            "Replace each existing data directory without retaining a backup."
        ),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )
    return parser.parse_args()


def load_tdc_dataset(dataset_name: str, path: Path):
    if dataset_name in ADME_DATASETS:
        return ADME(name=dataset_name, path=str(path))
    if dataset_name == "HIV":
        return HTS(name=dataset_name, path=str(path))
    if dataset_name == "Tox21":
        return Tox(name=dataset_name, label_name="NR-ER", path=str(path))

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def existing_data_files(path: Path) -> list[Path]:
    return sorted(path.iterdir()) if path.exists() else []


def generate_dataset(
    dataset_name: str,
    config: dict,
    split_seed: int,
    keep_largest_fragment: bool = True,
    replace_existing: bool = False,
) -> None:
    data_path = dataset_dir(config)
    if data_path.exists() and any(data_path.iterdir()) and not replace_existing:
        raise FileExistsError(
            f"Data already exists and will not be overwritten: {data_path}"
        )

    print(f"\nDownloading and transforming {dataset_name}\n")
    download_dir = data_path.parent / ".tdc" / data_path.name
    download_dir.mkdir(parents=True, exist_ok=True)
    data = load_tdc_dataset(dataset_name, download_dir)
    preprocessing = {"enabled": False}
    if keep_largest_fragment:
        preprocessing = standardize_tdc_dataset_largest_fragment(data)
        print(
            "Largest-fragment preprocessing: "
            f"{preprocessing['input_rows']} -> {preprocessing['output_rows']} rows; "
            f"{preprocessing['multi_fragment_rows']} multi-fragment rows; "
            f"{preprocessing['duplicate_rows_removed']} duplicate parents removed",
            flush=True,
        )
    elif isinstance(data, ADME):
        records = data.get_data(format="df").drop_duplicates(subset=["Drug"], keep="first")
        data.entity1 = records["Drug"]
        data.entity1_idx = records["Drug_ID"]
        data.y = records["Y"]

    with tempfile.TemporaryDirectory(prefix=".data_generation_", dir=data_path.parent) as temp_dir:
        staging_path = Path(temp_dir)
        split_counts = {}
        for split_method in ["random", "scaffold"]:
            split = data.get_split(
                method=split_method,
                seed=split_seed,
                frac=[0.7, 0.1, 0.2],
            )

            split_counts[split_method] = save_transformed_data(
                datasets=split,
                columns=config["columns"],
                folder_path=str(staging_path),
                choice=split_method,
                random_seed=split_seed,
            )

        staged_data_path = staging_path / "data"
        generated_files = sorted(staged_data_path.glob("*"))
        manifest = {
            "dataset": dataset_name,
            "task": config["task"],
            "columns": config["columns"],
            "tox21_endpoint": "NR-ER" if dataset_name == "Tox21" else None,
            "split_seed": split_seed,
            "split_fractions": [0.7, 0.1, 0.2],
            "split_counts": split_counts,
            "preprocessing": preprocessing,
            "files": {
                file.name: {"bytes": file.stat().st_size}
                for file in generated_files
                if file.is_file()
            },
        }
        (staged_data_path / "generation_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        previous_data_path = None
        if data_path.exists():
            if any(data_path.iterdir()) and not replace_existing:
                raise FileExistsError(f"Data already exists: {data_path}")
            previous_data_path = staging_path / "previous_data"
            data_path.replace(previous_data_path)
        try:
            staged_data_path.replace(data_path)
        except Exception:
            if previous_data_path is not None and not data_path.exists():
                previous_data_path.replace(data_path)
            raise

    print(f"Generated transformed data for {dataset_name}: {data_path}")


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config)

    unknown = sorted(set(args.datasets) - set(configs))
    if unknown:
        raise ValueError(
            f"Datasets not found in {args.config}: {unknown}. "
            f"Available datasets: {sorted(configs)}"
        )

    existing = {
        dataset_name: existing_data_files(dataset_dir(configs[dataset_name]))
        for dataset_name in args.datasets
    }
    existing = {name: files for name, files in existing.items() if files}
    if existing and not args.replace_existing:
        details = "\n".join(
            f"  {name}: {files[0].parent} ({len(files)} files)"
            for name, files in existing.items()
        )
        raise SystemExit(
            "Data files already exist. Nothing was generated or overwritten:\n"
            f"{details}"
        )

    for dataset_name in args.datasets:
        generate_dataset(
            dataset_name=dataset_name,
            config=configs[dataset_name],
            split_seed=args.split_seed,
            keep_largest_fragment=args.keep_largest_fragment,
            replace_existing=args.replace_existing,
        )


if __name__ == "__main__":
    main()
