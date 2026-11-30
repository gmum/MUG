"""Sampling utilities shared by the training entry points."""

from collections import Counter

import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


class CustomSampler(WeightedRandomSampler):
    """Read binary labels from the dataset containers used by this project."""

    def __init__(self, dataset) -> None:
        labels = self._get_labels(dataset)
        if not labels:
            raise ValueError("Cannot balance an empty dataset")
        counts = Counter(labels)
        weights = torch.as_tensor(
            [1.0 / counts[label] for label in labels],
            dtype=torch.double,
        )
        super().__init__(weights, num_samples=len(weights), replacement=True)

    def _get_labels(self, dataset):
        if isinstance(dataset, list):
            return [data.y.item() for data in dataset]
        if isinstance(dataset, pd.DataFrame):
            return list(dataset["Y"])
        if isinstance(dataset, torch.utils.data.dataset.ConcatDataset):
            return [data.y.item() for data in dataset]
        raise NotImplementedError(
            f"Unsupported dataset type for class balancing: {type(dataset).__name__}"
        )
