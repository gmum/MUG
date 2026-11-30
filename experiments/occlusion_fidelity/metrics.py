"""Atom ranking and occlusion metrics"""

import math

import numpy as np


FRACTION = 0.1
EPS = 1e-12
METRICS = ("DeltaFid", "FidDown", "DirectionalWinRate",  "TopDecreaseRate", "BottomNonDecreaseRate", "StrongDirectionalRate", "MeanDirection")


def rank_atoms(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return top and bottom atom indices, preserving the original tie order."""
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("Expected a non-empty vector of atom scores")
    count = math.ceil(FRACTION * scores.size)
    order = np.argsort(scores, kind="stable")
    return order[-count:], order[:count]


def fidelity_statistics(base: float, top: float, bottom: float) -> dict:
    """Compute all seven metrics from unmasked, top-masked, and bottom-masked variances."""
    variances = np.asarray([base, top, bottom], dtype=float)
    base_std, top_std, bottom_std = np.sqrt(np.clip(variances, 0.0, None))
    if not np.isfinite(variances).all() or base_std <= EPS:
        return dict.fromkeys(METRICS, math.nan)

    top_change = (top_std - base_std) / base_std
    bottom_change = (bottom_std - base_std) / base_std
    delta = bottom_change - top_change
    directional_win = float(delta > 0) + 0.5 * float(delta == 0)
    top_decrease = top_change < 0
    bottom_non_decrease = bottom_change >= 0
    return {
        "DeltaFid": delta,
        "FidDown": -top_change,
        "DirectionalWinRate": directional_win,
        "TopDecreaseRate": float(top_decrease),
        "BottomNonDecreaseRate": float(bottom_non_decrease),
        "StrongDirectionalRate": float(top_decrease and bottom_non_decrease),
        "MeanDirection": 2.0 * directional_win - 1.0,
    }
