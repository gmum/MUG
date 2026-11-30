#!/usr/bin/env python3
"""Train full, motif-withheld, and random-control GCNs."""

from __future__ import annotations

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
    graph_smiles,
    predict_uncertainty,
    random_removal_indices,
)
from experiments.element_withholding.run_experiment import _labels
from experiments.motif_withholding.methods import (
    CONDITIONS,
    free_indices,
    positive_indices,
    resolve_fragment,
    scan_motifs,
)
from src.device import best_device
from src.training.train_models import (
    evaluate_model,
    load_params,
    selection_metric,
    train_model,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "motif_withholding"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motifs", nargs="+", default=["fr_sulfone"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["Lipophilicity_AstraZeneca"])
    parser.add_argument("--model-indices", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--split", choices=("scaffold", "random"), default="scaffold")
    parser.add_argument("--mc-samples", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=800)
    parser.add_argument("--mc-seed", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.mc_samples <= 1:
        parser.error("--mc-samples must exceed one")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if any(index <= 0 for index in args.model_indices):
        parser.error("--model-indices must be positive")
    return args

def _history_rows(condition: str, losses: dict, metric: str) -> list[dict]:
    validation = losses.get(f"valid_{metric}", [])
    return [
        {
            "condition": condition,
            "epoch": epoch,
            "train_loss": loss,
            f"valid_{metric}": validation[epoch - 1],
            "is_best_epoch": epoch == losses.get("best_epoch"),
        }
        for epoch, loss in enumerate(losses["train"], start=1)
    ]


def _performance_rows(
    models: dict,
    test_dataset: Sequence,
    positive: Sequence[int],
    free: Sequence[int],
    dataset_name: str,
    task: str,
    batch_size: int,
) -> list[dict]:
    subsets = {
        "test_all": test_dataset,
        "test_motif_positive": [test_dataset[index] for index in positive],
        "test_motif_free": [test_dataset[index] for index in free],
    }
    rows = []
    for condition, model in models.items():
        for subset_name, subset in subsets.items():
            if not subset:
                continue
            metrics = evaluate_model(model, subset, task=task, batch_size=batch_size)
            for metric, value in metrics.items():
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
    records,
    fragment,
    dataset_name: str,
    task: str,
    model_index: int,
    model_seed: int,
    args: argparse.Namespace,
) -> list[dict]:
    rows = []
    seed = args.mc_seed + model_seed * 1_000_003
    for condition, model in models.items():
        print(f"  MC dropout: {condition}, molecules={len(test_dataset)}", flush=True)
        means, variances = predict_uncertainty(
            model,
            test_dataset,
            num_samples=args.mc_samples,
            batch_size=args.batch_size,
            seed=seed,
        )
        for test_index, (graph, record, mean, variance) in enumerate(
            zip(test_dataset, records, means, variances)
        ):
            prediction = (
                float(torch.sigmoid(torch.tensor(mean)).item())
                if task == "classification"
                else float(mean)
            )
            rows.append(
                {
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
                    "predictive_mean_raw": float(mean),
                    "prediction": prediction,
                    "variance": float(variance),
                    "predictive_std": math.sqrt(max(0.0, float(variance))),
                    "mc_samples": args.mc_samples,
                }
            )
    return rows


def run_cell(
    motif_code: str,
    dataset_name: str,
    model_index: int,
    configs: dict,
    args: argparse.Namespace,
) -> Path:
    fragment = resolve_fragment(motif_code)
    config = configs[dataset_name]
    data_dir = dataset_dir(config)
    model_dir = model_config_dir(config)
    cell_dir = (
        args.output_dir.expanduser().resolve()
        / fragment.code
        / dataset_name
        / f"model_{model_index}"
    )
    manifest_path = cell_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Skipping existing cell: {cell_dir}", flush=True)
        return cell_dir

    paths = {
        split: data_dir / f"{split}_{args.split}_transformed.pt"
        for split in ("train", "valid", "test")
    }
    datasets = {
        split: torch.load(path, map_location="cpu", weights_only=False)
        for split, path in paths.items()
    }
    records = {split: scan_motifs(dataset, fragment) for split, dataset in datasets.items()}
    positive = {split: positive_indices(rows) for split, rows in records.items()}
    free = {split: free_indices(rows) for split, rows in records.items()}
    if not positive["train"] or not positive["test"]:
        raise ValueError(f"{dataset_name} has no train/test molecules containing {fragment.code}")

    motif_train = [datasets["train"][index] for index in free["train"]]
    motif_valid = [datasets["valid"][index] for index in free["valid"]]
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
        graph
        for index, graph in enumerate(datasets["train"])
        if index not in random_removed["train"]
    ]
    random_valid = [
        graph
        for index, graph in enumerate(datasets["valid"])
        if index not in random_removed["valid"]
    ]

    if config["task"] == "classification":
        for subset in (motif_train, motif_valid, random_train, random_valid):
            if len(_labels(subset)) < 2:
                raise ValueError("Withholding removed a class from train or validation")

    subsets = {
        "full": (datasets["train"], datasets["valid"]),
        "motif_withheld": (motif_train, motif_valid),
        "random_control": (random_train, random_valid),
    }
    params = load_params(model_dir / "best_params.yml")
    if args.max_epochs is not None:
        params = {**params, "epochs_num": min(params["epochs_num"], args.max_epochs)}
    protocol = load_training_protocol(config, args.split)
    validation_metric, maximize = selection_metric(config["task"], dataset_name)
    device = best_device(args.device)

    cell_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    histories = []
    training_summary = []
    for condition in CONDITIONS:
        train_subset, valid_subset = subsets[condition]
        print(
            f"Training {dataset_name}/{fragment.code}/model_{model_index}/{condition} "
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

    performance = _performance_rows(
        models,
        datasets["test"],
        positive["test"],
        free["test"],
        dataset_name,
        config["task"],
        params["batch_size"],
    )
    uncertainty = _uncertainty_rows(
        models,
        datasets["test"],
        records["test"],
        fragment,
        dataset_name,
        config["task"],
        model_index,
        model_seed,
        args,
    )
    split_audit = [
        {
            "split": split,
            "total_molecules": len(datasets[split]),
            "motif_positive": len(positive[split]),
            "motif_free": len(free[split]),
            "motif_positive_fraction": len(positive[split]) / len(datasets[split]),
        }
        for split in ("train", "valid", "test")
    ]
    random_audit = [
        {
            "split": split,
            "removed_index": index,
            "smiles": graph_smiles(datasets[split][index]),
            "target": float(datasets[split][index].y.view(-1)[0].item()),
            "num_atoms": int(datasets[split][index].x.shape[0]),
        }
        for split, indices in random_removed.items()
        for index in sorted(indices)
    ]

    pd.DataFrame(histories).to_csv(cell_dir / "training_history.csv", index=False)
    pd.DataFrame(training_summary).to_csv(cell_dir / "training_summary.csv", index=False)
    pd.DataFrame(performance).to_csv(cell_dir / "performance.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(cell_dir / "molecule_uncertainty.csv", index=False)
    pd.DataFrame(split_audit).to_csv(cell_dir / "split_audit.csv", index=False)
    pd.DataFrame(random_audit).to_csv(cell_dir / "random_control_audit.csv", index=False)

    manifest = {
        "kind": "motif_withholding",
        "motif": {
            "code": fragment.code,
            "label": fragment.label,
            "smarts": fragment.smarts,
        },
        "dataset": dataset_name,
        "task": config["task"],
        "model_index": model_index,
        "model_seed": model_seed,
        "conditions": list(CONDITIONS),
        "parameters": params,
        "inputs": {split: str(path) for split, path in paths.items()},
        "settings": {
            "split": args.split,
            "mc_samples": args.mc_samples,
            "batch_size": args.batch_size,
            "mc_seed": args.mc_seed,
            "device": args.device,
            "max_epochs": args.max_epochs,
        },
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
    for motif in args.motifs:
        for dataset_name in args.datasets:
            for model_index in args.model_indices:
                run_cell(motif, dataset_name, model_index, configs, args)


if __name__ == "__main__":
    main()
