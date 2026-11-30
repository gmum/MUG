"""Small-molecule standardization used before creating data splits."""

from __future__ import annotations

from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover


_SALT_REMOVER = SaltRemover()


def remove_salts_and_keep_largest(mol: Chem.Mol | None) -> Chem.Mol | None:
    """Strip known salts and return the largest remaining fragment.
    """

    if mol is None:
        return None

    stripped = _SALT_REMOVER.StripMol(mol, dontRemoveEverything=True)
    fragments = Chem.GetMolFrags(stripped, asMols=True, sanitizeFrags=True)
    if not fragments:
        return None

    return max(
        fragments,
        key=lambda fragment: (
            fragment.GetNumHeavyAtoms(),
            fragment.GetNumAtoms(),
            Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True),
        ),
    )


def largest_fragment_smiles(smiles: str) -> str | None:
    """Convert a SMILES string to its canonical largest-fragment SMILES."""

    mol = Chem.MolFromSmiles(str(smiles))
    largest = remove_salts_and_keep_largest(mol)
    if largest is None:
        return None
    return Chem.MolToSmiles(largest, canonical=True, isomericSmiles=True)


def standardize_tdc_dataset_largest_fragment(dataset: Any) -> dict[str, Any]:
    """Standardize and deduplicate a loaded TDC dataset before splitting.
    """

    frame = dataset.get_data(format="df").copy()
    smiles_column = dataset.entity1_name
    identifier_column = f"{smiles_column}_ID"
    required_columns = {identifier_column, smiles_column, "Y"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(
            "TDC dataset is missing columns required for standardization: "
            f"{sorted(missing)}"
        )

    standardized_smiles: list[str] = []
    invalid: list[tuple[int, str]] = []
    multi_fragment_rows = 0
    for row_number, value in enumerate(frame[smiles_column].astype(str)):
        mol = Chem.MolFromSmiles(value)
        if mol is None:
            invalid.append((row_number, value))
            standardized_smiles.append("")
            continue
        if len(Chem.GetMolFrags(mol)) > 1:
            multi_fragment_rows += 1
        standardized = largest_fragment_smiles(value)
        if standardized is None:
            invalid.append((row_number, value))
            standardized_smiles.append("")
        else:
            standardized_smiles.append(standardized)

    if invalid:
        preview = "; ".join(
            f"row {row_number} ({smiles!r})" for row_number, smiles in invalid[:5]
        )
        raise ValueError(
            f"Largest-fragment preprocessing failed for {len(invalid)} records. "
            f"{preview}"
        )

    input_rows = len(frame)
    original_smiles = frame[smiles_column].astype(str)
    frame[smiles_column] = standardized_smiles
    changed_smiles_rows = int((original_smiles != frame[smiles_column]).sum())

    parent_counts = frame.groupby(smiles_column, sort=False).size()
    duplicate_parent_structures = int((parent_counts > 1).sum())
    conflicting_targets = frame.groupby(smiles_column, sort=False)["Y"].nunique(
        dropna=False
    )
    conflicting_target_parents = int((conflicting_targets > 1).sum())

    frame = frame.drop_duplicates(subset=[smiles_column], keep="first").reset_index(
        drop=True
    )
    dataset.entity1 = frame[smiles_column]
    dataset.entity1_idx = frame[identifier_column]
    dataset.y = frame["Y"]
    if hasattr(dataset, "convert_result"):
        dataset.convert_result = None

    return {
        "enabled": True,
        "method": "rdkit_salt_remover_then_largest_fragment",
        "largest_fragment_ranking": "heavy_atoms_then_total_atoms",
        "duplicate_parent_policy": "keep_first",
        "input_rows": input_rows,
        "output_rows": len(frame),
        "multi_fragment_rows": multi_fragment_rows,
        "changed_smiles_rows": changed_smiles_rows,
        "duplicate_rows_removed": input_rows - len(frame),
        "duplicate_parent_structures": duplicate_parent_structures,
        "conflicting_target_parents": conflicting_target_parents,
    }
