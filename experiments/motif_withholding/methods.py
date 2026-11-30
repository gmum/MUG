"""Motif-specific helpers for the withholding experiment."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import Fragments

from experiments.element_withholding.methods import graph_smiles


CONDITIONS = ("full", "motif_withheld", "random_control")


@dataclass(frozen=True)
class FragmentDefinition:
    code: str
    label: str
    smarts: str
    query: Chem.Mol


@dataclass(frozen=True)
class MotifRecord:
    molecule: Chem.Mol
    atom_indices: tuple[int, ...]
    match_count: int


def resolve_fragment(code: str) -> FragmentDefinition:
    """Resolve one public ``rdkit.Chem.Fragments.fr_*`` matcher."""
    if not code.startswith("fr_") or not hasattr(Fragments, code):
        raise ValueError(f"Unknown RDKit fragment: {code}")
    matcher = getattr(Fragments, code)
    query = inspect.signature(matcher).parameters["pattern"].default
    return FragmentDefinition(
        code=code,
        label=(matcher.__doc__ or code).strip(),
        smarts=Chem.MolToSmarts(query),
        query=query,
    )


def scan_motifs(dataset: Sequence, fragment: FragmentDefinition) -> list[MotifRecord]:
    """Find every motif occurrence and retain the union of matched atoms."""
    records = []
    with rdBase.BlockLogs():
        for index, graph in enumerate(dataset):
            molecule = Chem.MolFromSmiles(graph_smiles(graph))
            if molecule is None:
                raise ValueError(f"RDKit could not parse molecule {index}")
            if molecule.GetNumAtoms() != int(graph.x.shape[0]):
                raise ValueError(f"Atom-count mismatch for molecule {index}")
            matches = molecule.GetSubstructMatches(fragment.query, uniquify=True)
            atoms = tuple(sorted({atom for match in matches for atom in match}))
            records.append(MotifRecord(molecule, atoms, len(matches)))
    return records


def positive_indices(records: Sequence[MotifRecord]) -> list[int]:
    return [index for index, record in enumerate(records) if record.atom_indices]


def free_indices(records: Sequence[MotifRecord]) -> list[int]:
    return [index for index, record in enumerate(records) if not record.atom_indices]

