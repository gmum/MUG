"""Compute atom-level MUG localization around withheld motifs."""

from __future__ import annotations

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
    compute_mug,
    distance_statistics,
    distances_to_selected_atoms,
    graph_smiles,
)
from experiments.element_withholding.run_localization import _load_model
from experiments.motif_withholding.methods import (
    CONDITIONS,
    positive_indices,
    resolve_fragment,
    scan_motifs,
)
from src.device import best_device


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results" / "motif_withholding"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motifs", nargs="+", default=["fr_sulfone"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["Lipophilicity_AstraZeneca"])
    parser.add_argument("--model-indices", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--mc-samples", type=int)
    parser.add_argument(
        "--mc-batch-size",
        type=int,
        default=100,
        help="MC-dropout samples evaluated together for one molecule",
    )
    parser.add_argument("--mc-seed", type=int)
    parser.add_argument("--max-radius", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)
    if args.mc_batch_size <= 0:
        parser.error("--mc-batch-size must be positive")
    return args


def localize_cell(
    motif_code: str,
    dataset_name: str,
    model_index: int,
    args: argparse.Namespace,
) -> Path:
    fragment = resolve_fragment(motif_code)
    cell_dir = (
        args.results_dir.expanduser().resolve()
        / fragment.code
        / dataset_name
        / f"model_{model_index}"
    )
    manifest_path = cell_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    localization_manifest = cell_dir / "localization_manifest.json"
    if localization_manifest.exists():
        print(f"Skipping existing localization: {cell_dir}", flush=True)
        return cell_dir

    num_samples = args.mc_samples or int(manifest["settings"]["mc_samples"])
    mc_batch_size = min(args.mc_batch_size, num_samples)
    mc_seed = args.mc_seed if args.mc_seed is not None else int(manifest["settings"]["mc_seed"])
    test_dataset = torch.load(
        manifest["inputs"]["test"],
        map_location="cpu",
        weights_only=False,
    )
    records = scan_motifs(test_dataset, fragment)
    selected = positive_indices(records)
    device = best_device(args.device)
    model_seed = int(manifest["model_seed"])

    atom_rows = []
    distance_rows = []
    for condition in CONDITIONS:
        print(
            f"Localizing {dataset_name}/{fragment.code}/model_{model_index}/{condition}: "
            f"{len(selected)} molecules",
            flush=True,
        )
        model = _load_model(cell_dir, manifest, condition, test_dataset, device)
        for position, test_index in enumerate(selected, start=1):
            graph = test_dataset[test_index]
            record = records[test_index]
            distances = distances_to_selected_atoms(record.molecule, record.atom_indices)
            mug = compute_mug(
                model,
                graph,
                num_samples=num_samples,
                seed=mc_seed + model_seed * 1_000_003 + test_index,
                mc_batch_size=mc_batch_size,
            )
            absolute_total = float(np.abs(mug.scores).sum())
            common = {
                "motif": fragment.code,
                "dataset": dataset_name,
                "model_index": model_index,
                "model_seed": model_seed,
                "condition": condition,
                "test_index": test_index,
                "smiles": graph_smiles(graph),
                "target": float(graph.y.view(-1)[0].item()),
                "num_atoms": int(graph.x.shape[0]),
                "motif_atom_count": len(record.atom_indices),
                "motif_match_count": record.match_count,
                "variance": mug.variance,
                "predictive_std": math.sqrt(max(0.0, mug.variance)),
                "mug_absolute_total": absolute_total,
                "mug_signed_total": mug.attribution_sum,
                "completeness_residual": mug.completeness_residual,
                "mc_samples": num_samples,
                "mc_batch_size": mc_batch_size,
            }
            motif_atoms = set(record.atom_indices)
            for atom_index, score in enumerate(mug.scores):
                atom_rows.append(
                    {
                        **common,
                        "atom_index": atom_index,
                        "atomic_number": record.molecule.GetAtomWithIdx(atom_index).GetAtomicNum(),
                        "is_motif_atom": atom_index in motif_atoms,
                        "distance_to_motif": int(distances[atom_index]),
                        "mug_signed": float(score),
                        "mug_absolute": abs(float(score)),
                        "mug_absolute_fraction": (
                            abs(float(score)) / absolute_total
                            if absolute_total > 1e-12
                            else math.nan
                        ),
                    }
                )
            for row in distance_statistics(
                mug.scores,
                distances,
                max_radius=args.max_radius,
            ):
                distance_rows.append(
                    {
                        **common,
                        **row,
                        "absolute_share_enrichment": row["absolute_share"] - row["equal_share"],
                    }
                )
            if position % 10 == 0 or position == len(selected):
                print(f"  {position}/{len(selected)}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    atom_output = cell_dir / "atom_mug.csv"
    distance_output = cell_dir / "molecule_distance_statistics.csv"
    pd.DataFrame(atom_rows).to_csv(atom_output, index=False)
    pd.DataFrame(distance_rows).to_csv(distance_output, index=False)
    localization_manifest.write_text(
        json.dumps(
            {
                "kind": "motif_localization",
                "motif": fragment.code,
                "dataset": dataset_name,
                "model_index": model_index,
                "molecules": len(selected),
                "mc_samples": num_samples,
                "mc_batch_size": mc_batch_size,
                "mc_seed": mc_seed,
                "max_radius": args.max_radius,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Completed localization: {cell_dir}", flush=True)
    return cell_dir


def main() -> None:
    args = parse_args()
    for motif in args.motifs:
        for dataset_name in args.datasets:
            for model_index in args.model_indices:
                localize_cell(motif, dataset_name, model_index, args)


if __name__ == "__main__":
    main()
