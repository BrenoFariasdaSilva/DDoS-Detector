"""Sign- and rotation-invariant comparisons of explicitly selected PCA bases."""

from typing import Any

from itertools import combinations

import numpy as np
import pandas as pd

from Dashboards.research.contracts import Analysis


def basis(raw):
    """Require finite orthonormal row bases and explicit unique feature names."""
    names = raw.get("feature_names") if isinstance(raw, dict) else None
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("PCA feature identities unavailable")
    matrix = np.asarray(raw.get("component_coefficients"), dtype=float)
    if (
        matrix.ndim != 2
        or not 0 < matrix.shape[0] <= matrix.shape[1] == len(names) <= 512
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix @ matrix.T, np.eye(matrix.shape[0]), atol=1e-6)
    ):
        raise ValueError("PCA orthonormal basis unavailable or exceeds budget")
    return names, matrix


def stability_analyses(documents):
    """Compare shared top-k spans via principal angles, not signed coefficients."""
    rows: list[Any] = []
    if not 2 <= len(documents) <= 8:
        raise ValueError("Select two to eight PCA artifacts")
    for (left, a), (right, b) in combinations(documents.items(), 2):
        names_a, matrix_a = basis(a)
        names_b, matrix_b = basis(b)
        if set(names_a) != set(names_b):
            raise ValueError("PCA feature universes differ")
        k = min(len(matrix_a), len(matrix_b))
        index = {name: i for i, name in enumerate(names_b)}
        matrix_b = matrix_b[:k, [index[name] for name in names_a]]
        singular = np.linalg.svd(matrix_a[:k] @ matrix_b.T, compute_uv=False)
        angles = np.degrees(np.arccos(np.clip(singular, 0, 1)))
        rows.extend(
            {
                "comparison": f"{left} vs {right}",
                "shared_k": k,
                "angle_index": i + 1,
                "principal_angle_degrees": float(angle),
            }
            for i, angle in enumerate(angles)
        )
    return [
        Analysis(
            "PCA principal subspace stability",
            pd.DataFrame(rows),
            "angle_index",
            "principal_angle_degrees",
            "scatter",
            "comparison",
            "Compare identical preprocessing and feature scaling; zero angle means shared direction. Different files"
            " alone do not prove independent fits.",
        )
    ]
