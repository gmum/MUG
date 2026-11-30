"""Shared repository paths and experiment configuration."""

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "configs.yml"


def load_configs(path: Path) -> dict[str, dict]:
    with path.expanduser().open(encoding="utf-8") as handle:
        configs = yaml.safe_load(handle)
    return {config["dataset_name"]: config for config in configs.values()}


def repo_path(value: str | Path) -> Path:
    return (ROOT / Path(value).expanduser()).resolve()


def dataset_dir(config: dict) -> Path:
    return repo_path(config["path"])


def model_config_dir(config: dict) -> Path:
    if "model_config_dir" not in config:
        raise ValueError(f"No model_config_dir configured for {config['dataset_name']}")
    return repo_path(config["model_config_dir"])


def training_output_dir(config: dict) -> Path:
    return ROOT / "results" / "training" / dataset_dir(config).name


def load_training_protocol(config: dict, split: str) -> dict:
    path = model_config_dir(config) / f"{split}_training_manifest.json"
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {
        "scheduler_step": int(manifest["scheduler"]["step_size"]),
        "patience": int(manifest["early_stopping"]["patience"]),
        "min_delta": float(manifest["early_stopping"]["min_delta"]),
    }
