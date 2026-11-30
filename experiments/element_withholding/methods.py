"""Methods for the atom-withholding experiment."""

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from rdkit import Chem, rdBase
from torch_geometric.data import Batch

from src.attribution import (
    isolated_torch_seed,
    mug_signed_attribution,
    prepare_mc_dropout,
)
from src.model.GCN_model import GCN


CONDITIONS = ("full", "atom_withheld", "random_control")


@dataclass(frozen=True)
class MUGResult:
    scores: np.ndarray
    variance: float
    attribution_sum: float
    completeness_target: float
    completeness_residual: float


def resolve_atom(symbol: str) -> tuple[str, int]:
    """Return the canonical symbol and atomic number for one heavy atom."""
    raw = symbol.strip()
    canonical = raw[:1].upper() + raw[1:].lower()
    atomic_number = int(Chem.GetPeriodicTable().GetAtomicNumber(canonical))
    if atomic_number <= 1:
        raise ValueError("Choose an explicit heavy atom; hydrogen is implicit in these graphs")
    return Chem.GetPeriodicTable().GetElementSymbol(atomic_number), atomic_number


def graph_smiles(graph) -> str:
    value = graph.smiles
    if isinstance(value, (list, tuple)):
        value = value[0]
    return str(value)


def scan_atom_indices(
    dataset: Sequence,
    atomic_number: int,
) -> list[tuple[Chem.Mol, tuple[int, ...]]]:
    """Find atoms of the requested element and check the graph's atom count."""
    records = []
    with rdBase.BlockLogs():
        for index, graph in enumerate(dataset):
            molecule = Chem.MolFromSmiles(graph_smiles(graph))
            if molecule is None:
                raise ValueError(f"RDKit could not parse molecule {index}")
            if molecule.GetNumAtoms() != int(graph.x.shape[0]):
                raise ValueError(f"Atom-count mismatch for molecule {index}")
            selected = tuple(
                atom.GetIdx()
                for atom in molecule.GetAtoms()
                if atom.GetAtomicNum() == atomic_number
            )
            records.append((molecule, selected))
    return records


def random_removal_indices(
    dataset_size: int,
    removal_count: int,
    seed: int,
) -> set[int]:
    """Choose a uniform random subset of molecule indices."""
    if removal_count > dataset_size:
        raise ValueError("Cannot remove more molecules than the dataset contains")
    rng = np.random.default_rng(seed)
    return set(
        int(index)
        for index in rng.choice(dataset_size, size=removal_count, replace=False)
    )


def predict_uncertainty(
    model: GCN,
    dataset: Sequence,
    num_samples: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return MC-dropout predictive means and variances for a dataset."""
    means = np.empty(len(dataset), dtype=float)
    variances = np.empty(len(dataset), dtype=float)
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            batch = Batch.from_data_list(list(dataset[start:stop])).to(model.device)
            with isolated_torch_seed(model.device, seed + start):
                prepare_mc_dropout(model)
                mean, variance = model(
                    batch,
                    n_models=num_samples,
                    collect_grad=False,
                    collect_input_grad=False,
                )
            means[start:stop] = mean.detach().view(-1).cpu().numpy()
            variances[start:stop] = variance.detach().view(-1).cpu().numpy()
            model.final_conv_acts = None
            model.final_conv_grads = None
    return means, variances


def compute_mug(
    model: GCN,
    graph,
    num_samples: int,
    seed: int,
    eps: float = 1e-12,
    mc_batch_size: int = 1,
) -> MUGResult:
    """Compute MUG scores for every atom in one molecule."""
    batch = Batch.from_data_list([graph]).to(model.device)
    with isolated_torch_seed(model.device, seed):
        prepare_mc_dropout(model)
        _, variance_tensor = model(
            batch,
            n_models=num_samples,
            collect_grad=True,
            collect_input_grad=False,
            mc_batch_size=min(mc_batch_size, num_samples),
        )
    variance_tensor = variance_tensor.view(-1)
    if variance_tensor.numel() != 1:
        raise ValueError("MUG expects one molecular graph")
    variance_tensor.backward()

    activations = model.final_conv_acts
    gradients = model.final_conv_grads
    if activations is None or gradients is None:
        raise RuntimeError("The model did not retain final convolution gradients")
    num_atoms = int(graph.x.shape[0])
    scores_tensor = mug_signed_attribution(activations, gradients, num_atoms)
    scores = scores_tensor.detach().cpu().numpy().astype(float, copy=False)
    variance = float(variance_tensor.detach().cpu().item())
    attribution_sum = float(scores.sum())
    target = (2.0 / num_samples) * variance
    residual = (
        abs(attribution_sum - target) / abs(target)
        if abs(target) > eps
        else math.nan
    )
    model.final_conv_acts = None
    model.final_conv_grads = None
    return MUGResult(scores, variance, attribution_sum, target, residual)


def distances_to_selected_atoms(
    molecule: Chem.Mol,
    selected_atoms: Sequence[int],
) -> np.ndarray:
    """Return each atom's minimum bond distance from a selected atom."""
    if not selected_atoms:
        raise ValueError("At least one selected atom is required")
    distance_matrix = np.asarray(Chem.GetDistanceMatrix(molecule), dtype=float)
    selected = np.asarray(sorted(set(selected_atoms)), dtype=int)
    return distance_matrix[:, selected].min(axis=1).astype(int)


def distance_statistics(
    scores: Sequence[float],
    distances: Sequence[int],
    max_radius: int = 10,
    eps: float = 1e-12,
) -> list[dict]:
    """Summarize exact shells and cumulative MUG neighborhoods through radius."""
    values = np.asarray(scores, dtype=float)
    distances = np.asarray(distances, dtype=int)
    absolute_total = float(np.abs(values).sum())
    signed_total = float(values.sum())

    masks: list[tuple[str, str, int, np.ndarray]] = []
    for radius in range(max_radius + 1):
        masks.append(("shell", str(radius), radius, distances == radius))
        masks.append(("cumulative", str(radius), radius, distances <= radius))
    masks.append(("shell", f">{max_radius}", max_radius + 1, distances > max_radius))
    masks.append(
        (
            "cumulative",
            f"{max_radius}+",
            max_radius + 1,
            np.ones(len(distances), dtype=bool),
        )
    )

    rows = []
    for kind, radius, radius_order, mask in masks:
        absolute_sum = float(np.abs(values[mask]).sum())
        signed_sum = float(values[mask].sum())
        equal_share = 100.0 * float(mask.mean())
        rows.append(
            {
                "distance_kind": kind,
                "radius": radius,
                "radius_order": radius_order,
                "neighborhood_atom_count": int(mask.sum()),
                "absolute_mug": absolute_sum,
                "signed_mug": signed_sum,
                "absolute_share": (
                    100.0 * absolute_sum / absolute_total
                    if absolute_total > eps
                    else math.nan
                ),
                "signed_share": (
                    100.0 * signed_sum / signed_total
                    if abs(signed_total) > eps
                    else math.nan
                ),
                "equal_share": equal_share,
                "equal_absolute_mug": absolute_total * equal_share / 100.0,
            }
        )
    return rows
