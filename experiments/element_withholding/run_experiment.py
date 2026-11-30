"""Train full, atom-withheld, and random-removal-control GCNs from scratch."""

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from experiments.common import DATASETS, training_seed
from src.config import (
    DEFAULT_CONFIG, dataset_dir, load_configs, load_training_protocol, model_config_dir,
)
from experiments.element_withholding.methods import (
    CONDITIONS,
    graph_smiles,
    predict_uncertainty,
    random_removal_indices,
    resolve_atom,
    scan_atom_indices,
)
from src.training.train_models import (
    evaluate_model,
    load_params,
    selection_metric,
    train_model,
)

from src.device import best_device

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "element_withholding"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", nargs="+", default=["F"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["CYP3A4_Veith"])
    parser.add_argument("--model-indices", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--split", choices=("scaffold", "random"), default="scaffold")
    parser.add_argument("--mc-samples", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--mc-seed", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--max-epochs", type=int, help="Debug-only epoch cap")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.mc_samples <= 1:
        parser.error("--mc-samples must exceed one")
    if args.batch_size <= 0:
        parser.error("batch size must be positive")
    if any(index <= 0 for index in args.model_indices):
        parser.error("model indices must be positive")
    return args


def _labels(dataset: Sequence) -> set[float]:
    return {float(graph.y.view(-1)[0].item()) for graph in dataset}


def _history_rows(condition: str, losses: dict, validation_metric: str) -> list[dict]:
    validation = losses.get(f"valid_{validation_metric}", [])
    return [
        {
            "condition": condition,
            "epoch": epoch,
            "train_loss": train_loss,
            f"valid_{validation_metric}": validation[epoch - 1],
            "is_best_epoch": epoch == losses.get("best_epoch"),
        }
        for epoch, train_loss in enumerate(losses["train"], start=1)
    ]


def _performance_rows(
    models: dict,
    test_dataset: Sequence,
    positive_indices: Sequence[int],
    free_indices: Sequence[int],
    dataset_name: str,
    task: str,
    batch_size: int,
) -> list[dict]:
    subsets = {
        "test_all": test_dataset,
        "test_atom_positive": [test_dataset[index] for index in positive_indices],
        "test_atom_free": [test_dataset[index] for index in free_indices],
    }
    rows = []
    for condition, model in models.items():
        for subset_name, subset in subsets.items():
            if not subset:
                continue
            for metric, value in evaluate_model(
                model, subset, task=task, batch_size=batch_size
            ).items():
                rows.append(
                    {
                        "dataset": dataset_name,
                        "condition": condition,
                        "evaluation_subset": subset_name,
                        "molecules": len(subset),
                        "metric": metric,
                        "value": value,
                    }
                )
    return rows


def _uncertainty_rows(
    models: dict,
    test_dataset: Sequence,
    test_records,
    atom: str,
    atomic_number: int,
    dataset_name: str,
    task: str,
    model_index: int,
    model_seed: int,
    args: argparse.Namespace,
) -> list[dict]:
    selected_dataset = list(test_dataset)
    selected_records = list(test_records)

    rows = []
    seed = args.mc_seed + model_seed * 1_000_003
    for condition, model in models.items():
        print(f"  MC dropout: {condition}, molecules={len(selected_dataset)}", flush=True)
        means, variances = predict_uncertainty(
            model,
            selected_dataset,
            num_samples=args.mc_samples,
            batch_size=args.batch_size,
            seed=seed,
        )
        for test_index, (graph, (_, selected_atoms), mean, variance) in enumerate(
            zip(selected_dataset, selected_records, means, variances)
        ):
            count = len(selected_atoms)
            prediction = float(torch.sigmoid(torch.tensor(mean)).item()) if task == "classification" else float(mean)
            rows.append(
                {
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
                    "selected_atom_count": count,
                    "atom_group": str(count) if count < 3 else "3+",
                    "predictive_mean_raw": float(mean),
                    "prediction": prediction,
                    "variance": float(variance),
                    "predictive_std": math.sqrt(max(0.0, float(variance))),
                    "mc_samples": args.mc_samples,
                }
            )
    return rows


def run_cell(
    atom_input: str,
    dataset_name: str,
    model_index: int,
    configs: dict,
    args: argparse.Namespace,
) -> Path:
    atom, atomic_number = resolve_atom(atom_input)
    config = configs[dataset_name]
    data_dir = dataset_dir(config)
    model_dir = model_config_dir(config)
    cell_dir = args.output_dir.expanduser().resolve() / atom / dataset_name / f"model_{model_index}"
    settings = {
        "atom": atom,
        "atomic_number": atomic_number,
        "dataset": dataset_name,
        "model_index": model_index,
        "split": args.split,
        "mc_samples": args.mc_samples,
        "batch_size": args.batch_size,
        "mc_seed": args.mc_seed,
        "device": args.device,
        "max_epochs": args.max_epochs,
    }
    manifest_path = cell_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Skipping existing cell: {cell_dir}", flush=True)
        return cell_dir
    if cell_dir.exists():
        raise FileExistsError(f"Output cell already exists with different settings: {cell_dir}")

    paths = {
        split: data_dir / f"{split}_{args.split}_transformed.pt"
        for split in ("train", "valid", "test")
    }
    datasets = {
        split: torch.load(path, map_location="cpu", weights_only=False)
        for split, path in paths.items()
    }
    records = {
        split: scan_atom_indices(dataset, atomic_number)
        for split, dataset in datasets.items()
    }
    positive = {
        split: [index for index, (_, atoms) in enumerate(split_records) if atoms]
        for split, split_records in records.items()
    }
    free = {
        split: [index for index, (_, atoms) in enumerate(split_records) if not atoms]
        for split, split_records in records.items()
    }
    if not positive["train"] or not positive["test"]:
        raise ValueError(f"{dataset_name} has no usable train/test molecules containing {atom}")

    atom_withheld_train = [datasets["train"][index] for index in free["train"]]
    atom_withheld_valid = [datasets["valid"][index] for index in free["valid"]]
    if config["task"] == "classification":
        if len(_labels(atom_withheld_train)) < 2 or len(_labels(atom_withheld_valid)) < 2:
            raise ValueError("Atom withholding removed a class from train or validation")

    model_seed = training_seed(model_index)
    random_removed = {
        split: random_removal_indices(
            dataset_size=len(datasets[split]),
            removal_count=len(positive[split]),
            seed=model_seed * 1_000_003 + offset,
        )
        for offset, split in enumerate(("train", "valid"))
    }
    random_train = [
        graph for index, graph in enumerate(datasets["train"])
        if index not in random_removed["train"]
    ]
    random_valid = [
        graph for index, graph in enumerate(datasets["valid"])
        if index not in random_removed["valid"]
    ]
    if config["task"] == "classification":
        if len(_labels(random_train)) < 2 or len(_labels(random_valid)) < 2:
            raise ValueError("Random removal removed a class from train or validation")

    subsets = {
        "full": (datasets["train"], datasets["valid"]),
        "atom_withheld": (atom_withheld_train, atom_withheld_valid),
        "random_control": (random_train, random_valid),
    }
    params = load_params(model_dir / "best_params.yml")
    if args.max_epochs is not None:
        params = {**params, "epochs_num": min(params["epochs_num"], args.max_epochs)}
    protocol = load_training_protocol(config, args.split)
    validation_metric, maximize = selection_metric(config["task"], dataset_name)
    device = best_device(args.device)

    cell_dir.mkdir(parents=True)
    models = {}
    histories = []
    training_summary = []
    for condition in CONDITIONS:
        train_subset, valid_subset = subsets[condition]
        print(
            f"Training {dataset_name}/{atom}/model_{model_index}/{condition} "
            f"(train={len(train_subset)}, valid={len(valid_subset)})",
            flush=True,
        )
        model, losses = train_model(
            dataset=train_subset,
            dataset_name=dataset_name,
            task=config["task"],
            params=params,
            model_seed=model_seed,
            scheduler_step=protocol["scheduler_step"],
            validation_dataset=valid_subset,
            early_stopping_metric=validation_metric,
            early_stopping_maximize=maximize,
            early_stopping_patience=protocol["patience"],
            early_stopping_min_delta=protocol["min_delta"],
            requested_device=str(device),
        )
        models[condition] = model
        histories.extend(_history_rows(condition, losses, validation_metric))
        training_summary.append(
            {
                "condition": condition,
                "train_molecules": len(train_subset),
                "valid_molecules": len(valid_subset),
                "best_epoch": losses.get("best_epoch"),
                "validation_metric": validation_metric,
                "best_validation_score": losses.get("best_validation_score"),
            }
        )
        torch.save(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            cell_dir / f"{condition}_model.pt",
        )

    uncertainty = _uncertainty_rows(
        models,
        datasets["test"],
        records["test"],
        atom,
        atomic_number,
        dataset_name,
        config["task"],
        model_index,
        model_seed,
        args,
    )


    pd.DataFrame(training_summary).to_csv(cell_dir / "training_summary.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(cell_dir / "molecule_uncertainty.csv", index=False)

    manifest = {
        "settings": settings,
        "task": config["task"],
        "model_seed": model_seed,
        "parameters": params,
        "conditions": list(CONDITIONS),
        "inputs": {split: str(path) for split, path in paths.items()},
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Completed: {cell_dir}", flush=True)
    return cell_dir


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config)
    for atom in args.atoms:
        for dataset_name in args.datasets:
            for model_index in args.model_indices:
                run_cell(atom, dataset_name, model_index, configs, args)


if __name__ == "__main__":
    main()
