"""Helpers"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from src.config import dataset_dir, training_output_dir
from src.model.GCN_model import GCN


DATASETS = (
    "Caco2_Wang",
    "Lipophilicity_AstraZeneca",
    "Solubility_AqSolDB",
    "BBB_Martins",
    "Tox21",
    "CYP3A4_Veith",
)
REGRESSION_DATASETS = DATASETS[:3]
CLASSIFICATION_DATASETS = DATASETS[3:]
DATASET_LABELS = {
    "Caco2_Wang": "Caco2",
    "Lipophilicity_AstraZeneca": "Lipophilicity",
    "Solubility_AqSolDB": "AqSolDB",
    "BBB_Martins": "BBBP",
    "Tox21": "Tox21",
    "CYP3A4_Veith": "CYP3A4",
}
DATASET_ORDER = tuple(DATASET_LABELS[name] for name in DATASETS)


def training_seed(model_index: int) -> int:
    return model_index - 1


def seed_for(base_seed: int, *labels: object) -> int:
    """Derive a stable seed without Python's randomized hash function."""

    value = int(base_seed) + 1
    for character in "|".join(map(str, labels)):
        value = (value * 31 + ord(character)) % (2**31 - 1)
    return value


def load_gcn(
    *,
    config: dict,
    split: str,
    model_index: int,
    checkpoint_root: Path | None = None,
) -> tuple[GCN, object, int]:
    dataset_root = dataset_dir(config)
    test_path = dataset_root / f"test_{split}_transformed.pt"
    model_dir = checkpoint_root if checkpoint_root is not None else training_output_dir(config)
    params_path = model_dir / "best_params.yml"
    checkpoint = model_dir / f"{split}_model_{model_index}.pt"
    missing = [path for path in (test_path, params_path, checkpoint) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing table inputs:\n" + "\n".join(f"  {p}" for p in missing))

    dataset = torch.load(test_path, map_location="cpu", weights_only=False)
    with params_path.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    model = GCN(
        layers_num=params["layers_num"],
        model_dim=params["model_dim"],
        dropout_rate=params["dropout_rate"],
        input_dim=dataset[0].x.shape[1],
        output_dim=dataset[0].y.shape[0],
        task=config["task"],
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    seed = training_seed(model_index)
    return model, dataset, seed
