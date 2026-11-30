"""Compute atom-level MUG scores and their distance from a selected atom type."""

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from experiments.common import DATASETS
from experiments.element_withholding.methods import (
    CONDITIONS,
    compute_mug,
    distance_statistics,
    distances_to_selected_atoms,
    graph_smiles,
    resolve_atom,
    scan_atom_indices,
)
from src.device import best_device
from src.model.GCN_model import GCN


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results" / "element_withholding"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", nargs="+", default=["F"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["CYP3A4_Veith"])
    parser.add_argument("--model-indices", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--mc-samples", type=int, help="Defaults to the experiment value")
    parser.add_argument(
        "--mc-batch-size",
        type=int,
        default=800,
        help="MC-dropout samples evaluated together for one molecule",
    )
    parser.add_argument("--max-radius", type=int, default=10)
    parser.add_argument("--mc-seed", type=int, help="Defaults to the experiment value")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)
    if args.mc_samples is not None and args.mc_samples <= 1:
        parser.error("--mc-samples must exceed one")
    if args.mc_batch_size <= 0:
        parser.error("--mc-batch-size must be positive")
    if args.max_radius < 0:
        parser.error("max radius must be non-negative")
    return args


def _load_model(
    cell_dir: Path,
    manifest: dict,
    condition: str,
    test_dataset: Sequence,
    device: torch.device,
) -> GCN:
    params = manifest["parameters"]
    model = GCN(
        layers_num=params["layers_num"],
        model_dim=params["model_dim"],
        dropout_rate=params["dropout_rate"],
        input_dim=test_dataset[0].x.shape[1],
        output_dim=test_dataset[0].y.shape[0],
        task=manifest["task"],
    )
    state = torch.load(
        cell_dir / f"{condition}_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    return model.to(device)


def localize_cell(
    atom_input: str,
    dataset_name: str,
    model_index: int,
    args: argparse.Namespace,
) -> Path:
    atom, atomic_number = resolve_atom(atom_input)
    cell_dir = (
        args.results_dir.expanduser().resolve()
        / atom
        / dataset_name
        / f"model_{model_index}"
    )
    manifest_path = cell_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run the experiment first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    num_samples = args.mc_samples or int(manifest["settings"]["mc_samples"])
    mc_batch_size = min(args.mc_batch_size, num_samples)
    mc_seed_base = (
        args.mc_seed
        if args.mc_seed is not None
        else int(manifest["settings"]["mc_seed"])
    )
    settings = {
        "atom": atom,
        "atomic_number": atomic_number,
        "dataset": dataset_name,
        "model_index": model_index,
        "mc_samples": num_samples,
        "mc_batch_size": mc_batch_size,
        "max_radius": args.max_radius,
        "mc_seed": mc_seed_base,
        "device": args.device,
    }
    localization_manifest_path = cell_dir / "localization_manifest.json"
    if localization_manifest_path.exists():
        print(f"Skipping existing localization: {cell_dir}", flush=True)
        return cell_dir

    test_path = Path(manifest["inputs"]["test"])
    test_dataset = torch.load(test_path, map_location="cpu", weights_only=False)
    atom_records = scan_atom_indices(test_dataset, atomic_number)
    positive_indices = [
        index for index, (_, selected) in enumerate(atom_records) if selected
    ]
    if not positive_indices:
        raise ValueError(f"No test molecules contain {atom}")

    device = best_device(args.device)
    model_seed = int(manifest["model_seed"])
    atom_rows = []
    distance_rows = []
    for condition in CONDITIONS:
        print(
            f"Localizing {dataset_name}/{atom}/model_{model_index}/{condition}: "
            f"{len(positive_indices)} molecules",
            flush=True,
        )
        model = _load_model(cell_dir, manifest, condition, test_dataset, device)
        for position, test_index in enumerate(positive_indices, start=1):
            graph = test_dataset[test_index]
            molecule, selected_atoms = atom_records[test_index]
            distances = distances_to_selected_atoms(molecule, selected_atoms)
            mug = compute_mug(
                model,
                graph,
                num_samples=num_samples,
                seed=mc_seed_base + model_seed * 1_000_003 + test_index,
                mc_batch_size=mc_batch_size,
            )
            absolute_total = float(np.abs(mug.scores).sum())
            common = {
                "atom": atom,
                "atomic_number": atomic_number,
                "dataset": dataset_name,
                "model_index": model_index,
                "model_seed": model_seed,
                "condition": condition,
                "test_index": test_index,
                "smiles": graph_smiles(graph),
                "target": float(graph.y.view(-1)[0].item()),
                "num_atoms": int(graph.x.shape[0]),
                "selected_atom_count": len(selected_atoms),
                "variance": mug.variance,
                "predictive_std": math.sqrt(max(0.0, mug.variance)),
                "mug_absolute_total": absolute_total,
                "mug_signed_total": mug.attribution_sum,
                "completeness_target": mug.completeness_target,
                "completeness_residual": mug.completeness_residual,
                "mc_samples": num_samples,
                "mc_batch_size": mc_batch_size,
            }
            selected_set = set(selected_atoms)
            for atom_index, score in enumerate(mug.scores):
                atom_rows.append(
                    {
                        **common,
                        "atom_index": atom_index,
                        "atom_atomic_number": molecule.GetAtomWithIdx(atom_index).GetAtomicNum(),
                        "is_selected_atom": atom_index in selected_set,
                        "distance_to_selected_atom": int(distances[atom_index]),
                        "mug_signed": float(score),
                        "mug_absolute": abs(float(score)),
                        "mug_absolute_fraction": (
                            abs(float(score)) / absolute_total
                            if absolute_total > 1e-12
                            else math.nan
                        ),
                    }
                )

            statistics = distance_statistics(
                mug.scores,
                distances,
                max_radius=args.max_radius,
            )
            for row in statistics:
                distance_rows.append(
                    {
                        **common,
                        **row,
                        "absolute_share_enrichment": (
                            row["absolute_share"] - row["equal_share"]
                        ),
                    }
                )
            if position % 25 == 0 or position == len(positive_indices):
                print(f"  {position}/{len(positive_indices)}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    atom_output = cell_dir / "atom_mug.csv"
    distance_output = cell_dir / "molecule_distance_statistics.csv"
    pd.DataFrame(atom_rows).to_csv(atom_output, index=False)
    pd.DataFrame(distance_rows).to_csv(distance_output, index=False)
    localization_manifest = {
        "settings": settings,
        "molecules": len(positive_indices),
        "outputs": {
            "atom_mug": str(atom_output),
            "distance_statistics": str(distance_output),
        },
    }
    localization_manifest_path.write_text(
        json.dumps(localization_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Completed localization: {cell_dir}", flush=True)
    return cell_dir


def main() -> None:
    args = parse_args()
    for atom in args.atoms:
        for dataset_name in args.datasets:
            for model_index in args.model_indices:
                localize_cell(atom, dataset_name, model_index, args)


if __name__ == "__main__":
    main()
