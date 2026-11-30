"""Train the saved GCN models used by the paper experiments.
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch_geometric.loader import DataLoader

from src.config import (
    DEFAULT_CONFIG, dataset_dir, load_configs, load_training_protocol,
    model_config_dir, training_output_dir,
)
from src.device import best_device
from src.model.GCN_model import GCN
from src.training.samplers import CustomSampler


PARAMETER_FILES = {
    "Caco2_Wang": "caco2_best_params.yml",
    "Lipophilicity_AstraZeneca": "lip_best_params.yml",
    "Solubility_AqSolDB": "aqsol_best_params.yml",
    "BBB_Martins": "bbbp_best_params.yml",
    "Tox21": "tox_best_params.yml",
    "CYP3A4_Veith": "cyp_best_params.yml",
}
IMBALANCED_DATASETS = {"BBB_Martins", "Tox21"}


def selection_metric(task: str, dataset_name: str) -> tuple[str, bool]:
    """Return the validation metric and whether a larger value is better."""
    if task == "regression":
        return "rmse", False
    if task == "classification":
        metric = "auprc" if dataset_name in IMBALANCED_DATASETS else "roc_auc"
        return metric, True
    raise ValueError(f"Unsupported task: {task}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Datasets to train. Defaults to datasets with model configurations.",
    )
    parser.add_argument(
        "--split",
        choices=["scaffold", "random"],
        default="scaffold",
    )
    parser.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument(
        "--scheduler-step",
        type=int,
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="Stop after this many epochs without validation improvement.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        help="Minimum validation improvement required to reset patience.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )
    parser.add_argument(
        "--params-dir",
        type=Path,
        help="Optional directory of legacy <dataset>_best_params.yml files.",
    )
    return parser.parse_args()


def load_params(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    required = {
        "batch_size",
        "dropout_rate",
        "epochs_num",
        "layers_num",
        "lr",
        "model_dim",
        "weight_decay",
    }
    missing = required - set(params)
    if missing:
        raise ValueError(f"{path} is missing parameters: {sorted(missing)}")
    return params


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    dataset,
    dataset_name: str,
    task: str,
    params: dict,
    model_seed: int,
    scheduler_step: int,
    validation_dataset=None,
    early_stopping_metric: str | None = None,
    early_stopping_maximize: bool = False,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    requested_device: str = "auto",
) -> tuple[GCN, dict]:
    if (validation_dataset is None) != (early_stopping_metric is None):
        raise ValueError(
            "validation_dataset and early_stopping_metric must be provided together"
        )
    if early_stopping_patience is not None and early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be positive")
    if early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be non-negative")

    set_seed(model_seed)

    model = GCN(
        layers_num=params["layers_num"],
        model_dim=params["model_dim"],
        dropout_rate=params["dropout_rate"],
        input_dim=dataset[0].x.shape[1],
        output_dim=dataset[0].y.shape[0],
        task=task,
    )
    device = best_device(requested_device)
    model = model.to(device)

    if task == "classification":
        criterion = torch.nn.BCEWithLogitsLoss()
    elif task == "regression":
        criterion = torch.nn.MSELoss()
    else:
        raise ValueError(f"Unsupported task: {task}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=scheduler_step,
        gamma=0.5,
    )

    if dataset_name in IMBALANCED_DATASETS:
        loader = DataLoader(
            dataset,
            batch_size=params["batch_size"],
            sampler=CustomSampler(dataset),
            shuffle=False,
        )
    else:
        generator = torch.Generator().manual_seed(model_seed)
        loader = DataLoader(
            dataset,
            batch_size=params["batch_size"],
            shuffle=True,
            generator=generator,
        )
    model.train()

    epoch_losses = {"train": []}
    best_state = None
    best_score = -np.inf if early_stopping_maximize else np.inf
    best_epoch = None
    epochs_without_improvement = 0
    epoch_progress = tqdm(
        range(params["epochs_num"]),
        desc=f"{dataset_name} seed={model_seed}",
        unit="epoch",
        dynamic_ncols=True,
        file=sys.stdout,
    )
    for epoch in epoch_progress:
        loss_sum = 0.0
        graph_count = 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            prediction = model(batch, collect_grad=False)[0].view(-1)
            target = batch.y.to(torch.float32).view(-1)
            loss = criterion(prediction, target)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * batch.num_graphs
            graph_count += batch.num_graphs
        scheduler.step()

        train_loss = loss_sum / graph_count
        epoch_losses["train"].append(train_loss)

        progress_values = {"train_loss": f"{train_loss:.6f}"}
        if validation_dataset is not None:
            validation_score = evaluate_model(
                model=model,
                dataset=validation_dataset,
                task=task,
                batch_size=params["batch_size"],
            )[early_stopping_metric]
            epoch_losses.setdefault(f"valid_{early_stopping_metric}", []).append(
                validation_score
            )
            progress_values[f"valid_{early_stopping_metric}"] = (
                f"{validation_score:.6f}"
            )

            if early_stopping_maximize:
                improved = validation_score > best_score + early_stopping_min_delta
            else:
                improved = validation_score < best_score - early_stopping_min_delta
            if np.isfinite(validation_score) and (best_state is None or improved):
                best_score = validation_score
                best_epoch = epoch + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        epoch_progress.set_postfix(progress_values)

        if (
            validation_dataset is not None
            and early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            tqdm.write(
                f"  early stopping at epoch {epoch + 1}; "
                f"best epoch={best_epoch}, best validation_{early_stopping_metric}="
                f"{best_score:.6f}",
                file=sys.stdout,
            )
            break

        if validation_dataset is not None:
            model.train()

    if validation_dataset is not None and best_state is None:
        raise RuntimeError(
            f"No finite validation_{early_stopping_metric} score was observed"
        )
    if best_state is not None:
        model.load_state_dict(best_state)
        epoch_losses["best_epoch"] = best_epoch
        epoch_losses["best_validation_score"] = float(best_score)

    return model, epoch_losses


def evaluate_model(model: GCN, dataset, task: str, batch_size: int) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    targets = []
    predictions = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device, non_blocking=True)
            prediction = model(batch, collect_grad=False)[0].view(-1)
            if task == "classification":
                prediction = torch.sigmoid(prediction)
            predictions.extend(prediction.detach().cpu().tolist())
            targets.extend(batch.y.view(-1).detach().cpu().tolist())

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    if task == "regression":
        mse = mean_squared_error(targets, predictions)
        return {
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(targets, predictions)),
            "r2": float(r2_score(targets, predictions)),
        }

    probabilities = predictions
    labels = (probabilities >= 0.5).astype(int)
    metrics = {"accuracy": float(accuracy_score(targets, labels))}
    try:
        metrics["roc_auc"] = float(roc_auc_score(targets, probabilities))
        metrics["auprc"] = float(average_precision_score(targets, probabilities))
    except ValueError:
        metrics["roc_auc"] = float("nan")
        metrics["auprc"] = float("nan")
    return metrics


def write_report(rows: list[dict], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "model", "seed", "data_split", "metric", "value"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_loss_report(losses: dict[int, dict[str, list[float]]], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "epoch", "train_loss"],
        )
        writer.writeheader()
        for model_index, history in losses.items():
            for epoch, train_loss in enumerate(history["train"], start=1):
                writer.writerow(
                    {
                        "model": model_index,
                        "epoch": epoch,
                        "train_loss": train_loss,
                    }
                )


def plot_report(
    losses: dict[int, dict[str, list[float]]],
    rows: list[dict],
    output: Path,
) -> None:
    metric_names = list(dict.fromkeys(row["metric"] for row in rows))
    figure, axes = plt.subplots(
        1,
        len(metric_names) + 1,
        figsize=(5 * (len(metric_names) + 1), 4),
    )

    for model_index, history in losses.items():
        epochs = range(1, len(history["train"]) + 1)
        axes[0].plot(
            epochs,
            history["train"],
            label=f"model {model_index}",
        )
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()

    data_splits = list(dict.fromkeys(row["data_split"] for row in rows))
    for axis, metric in zip(axes[1:], metric_names):
        for position, data_split in enumerate(data_splits):
            values = [
                row["value"]
                for row in rows
                if row["metric"] == metric and row["data_split"] == data_split
            ]
            axis.bar(position, np.nanmean(values), alpha=0.5)
            axis.scatter([position] * len(values), values, color="black", s=18)
        axis.set(
            title=metric,
            xticks=range(len(data_splits)),
            xticklabels=data_splits,
        )

    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def checkpoint_path(model_dir: Path, split: str, model_index: int) -> Path:
    return model_dir / f"{split}_model_{model_index}.pt"


def train_dataset(
    dataset_name: str,
    config: dict,
    params_path: Path,
    split: str,
    model_seeds: list[int],
    scheduler_step: int,
    patience: int,
    min_delta: float,
) -> None:
    data_dir = dataset_dir(config)
    model_dir = training_output_dir(config)
    params = load_params(params_path)
    train_dataset = torch.load(
        data_dir / f"train_{split}_transformed.pt",
        map_location="cpu",
        weights_only=False,
    )
    valid_dataset = torch.load(
        data_dir / f"valid_{split}_transformed.pt",
        map_location="cpu",
        weights_only=False,
    )
    test_dataset = torch.load(
        data_dir / f"test_{split}_transformed.pt",
        map_location="cpu",
        weights_only=False,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(params_path, model_dir / "best_params.yml")

    report_rows = []
    loss_histories = {}
    manifest_path = model_dir / f"{split}_training_manifest.json"
    manifest = {
        "dataset": dataset_name,
        "task": config["task"],
        "tox21_endpoint": "NR-ER" if dataset_name == "Tox21" else None,
        "split": split,
        "training_data": "train",
        "validation_data": "valid",
        "early_stopping": {"patience": patience, "min_delta": min_delta},
        "model_seeds": list(model_seeds),
        "scheduler": {"name": "StepLR", "step_size": scheduler_step, "gamma": 0.5},
        "parameters": params,
        "checkpoints": {},
    }
    metric, maximize = selection_metric(config["task"], dataset_name)
    for model_index, model_seed in enumerate(model_seeds, start=1):
        output = checkpoint_path(model_dir, split, model_index)
        print(
            f"Training {dataset_name}: split={split}, "
            f"model={model_index}, seed={model_seed}",
            flush=True,
        )
        model, losses = train_model(
            dataset=train_dataset,
            dataset_name=dataset_name,
            task=config["task"],
            params=params,
            model_seed=model_seed,
            scheduler_step=scheduler_step,
            validation_dataset=valid_dataset,
            early_stopping_metric=metric,
            early_stopping_maximize=maximize,
            early_stopping_patience=patience,
            early_stopping_min_delta=min_delta,
        )
        loss_histories[model_index] = losses

        for data_split, evaluation_dataset in [
            ("train", train_dataset),
            ("valid", valid_dataset),
            ("test", test_dataset),
        ]:
            metrics = evaluate_model(
                model=model,
                dataset=evaluation_dataset,
                task=config["task"],
                batch_size=params["batch_size"],
            )
            print(
                f"  {data_split}: "
                + ", ".join(f"{name}={value:.4f}" for name, value in metrics.items()),
                flush=True,
            )
            report_rows.extend(
                {
                    "dataset": dataset_name,
                    "model": model_index,
                    "seed": model_seed,
                    "data_split": data_split,
                    "metric": metric,
                    "value": value,
                }
                for metric, value in metrics.items()
            )

        state_dict = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        }
        torch.save(state_dict, output)
        manifest["checkpoints"][str(model_index)] = {
            "seed": model_seed,
            "file": output.name,
            "best_epoch": losses["best_epoch"],
            "best_validation_metric": metric,
            "best_validation_score": losses["best_validation_score"],
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Saved {output}", flush=True)

        write_report(report_rows, model_dir / f"{split}_performance.csv")
        write_loss_report(
            loss_histories,
            model_dir / f"{split}_loss_by_epoch.csv",
        )

    plot_path = model_dir / f"{split}_training_report.png"
    plot_report(loss_histories, report_rows, plot_path)
    print(f"Saved report and plot in {model_dir}", flush=True)


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config)
    datasets = args.datasets or [
        name for name, config in configs.items()
        if "model_config_dir" in config or (args.params_dir is not None and name in PARAMETER_FILES)
    ]
    if not datasets:
        raise ValueError(f"No model configurations found in {args.config}")

    unknown = sorted(set(datasets) - set(configs))
    if unknown:
        raise ValueError(
            f"Datasets not found in {args.config}: {unknown}. "
            f"Available datasets: {sorted(configs)}"
        )
    if args.params_dir is not None:
        unsupported = sorted(set(datasets) - set(PARAMETER_FILES))
        if unsupported:
            raise ValueError(f"No legacy parameter filename for: {unsupported}")
    if len(set(args.model_seeds)) != len(args.model_seeds):
        raise ValueError("Model seeds must be unique")

    jobs = []
    for dataset_name in datasets:
        config = configs[dataset_name]
        path = dataset_dir(config)
        data_paths = [
            path / f"{name}_{args.split}_transformed.pt"
            for name in ["train", "valid", "test"]
        ]
        if args.params_dir is None:
            params_path = model_config_dir(config) / "best_params.yml"
            protocol_split = args.split
            if not (params_path.parent / f"{protocol_split}_training_manifest.json").exists():
                protocol_split = "scaffold"
            protocol = load_training_protocol(config, protocol_split)
        else:
            params_path = args.params_dir.expanduser().resolve() / PARAMETER_FILES[dataset_name]
            protocol = {"scheduler_step": 30, "patience": 15, "min_delta": 0.0}
        for key in protocol:
            override = getattr(args, key)
            if override is not None:
                protocol[key] = override
        if protocol["scheduler_step"] <= 0 or protocol["patience"] <= 0 or protocol["min_delta"] < 0:
            raise ValueError("Scheduler step and patience must be positive, and min_delta non-negative.")
        model_dir = training_output_dir(config)
        outputs = [
            checkpoint_path(model_dir, args.split, index)
            for index in range(1, len(args.model_seeds) + 1)
        ]

        missing_data = [data_path for data_path in data_paths if not data_path.exists()]
        if missing_data:
            raise FileNotFoundError(
                "Missing transformed data:\n"
                + "\n".join(f"  {data_path}" for data_path in missing_data)
                + "\n"
                f"Run python -m src.data.generate_data --datasets {dataset_name}"
            )
        if not params_path.exists():
            raise FileNotFoundError(f"Missing model parameters: {params_path}")
        existing = [path for path in outputs if path.exists()]
        if existing:
            raise SystemExit(
                "Model checkpoints already exist. Nothing was trained or overwritten:\n"
                + "\n".join(f"  {path}" for path in existing)
            )
        jobs.append((dataset_name, params_path, protocol))

    for dataset_name, params_path, protocol in jobs:
        train_dataset(
            dataset_name=dataset_name,
            config=configs[dataset_name],
            params_path=params_path,
            split=args.split,
            model_seeds=args.model_seeds,
            **protocol,
        )


if __name__ == "__main__":
    main()
