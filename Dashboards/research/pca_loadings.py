"""PCA component coefficient and contribution views from fitted sidecars."""

import numpy as np
import pandas as pd

from Dashboards.research.contracts import Analysis


def loading_analyses(frame, raw=None):
    """Do not infer feature identities or coefficients from explained variance alone."""
    if not isinstance(raw, dict) or not isinstance(raw.get("feature_names"), list):
        return []
    names = raw["feature_names"]
    try:
        matrix = np.asarray(raw.get("component_coefficients"), dtype=float)
    except (TypeError, ValueError):
        return []
    if (
        matrix.ndim != 2
        or matrix.shape[1] != len(names)
        or not len(names)
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
        or not np.isfinite(matrix).all()
        or not np.allclose((matrix**2).sum(axis=1), 1, atol=1e-6)
    ):
        return []
    if "n_components" in raw and raw["n_components"] != matrix.shape[0]:
        return []
    table = pd.DataFrame(matrix, columns=names)
    table.insert(0, "component", [f"PC{i + 1}" for i in range(len(table))])
    long = table.melt(id_vars="component", var_name="feature", value_name="coefficient")
    long["squared_contribution"] = long.coefficient**2
    return [
        Analysis(
            "PCA component coefficient matrix",
            table,
            "component",
            "component",
            "matrix",
        ),
        Analysis(
            "PCA squared coefficient contribution",
            long,
            "feature",
            "squared_contribution",
            "bar",
            "component",
            "Squared unit eigenvector coefficients; not supervised feature importance.",
        ),
    ]
