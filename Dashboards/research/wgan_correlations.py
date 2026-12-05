"""Render explicitly persisted correlation matrices with collapse semantics."""

from typing import Any

import numpy as np
import pandas as pd

from Dashboards.research.contracts import Analysis


def correlation_analyses(frame, raw=None):
    """Require matching finite symmetric matrices and unique feature names."""
    output: list[Any] = []
    if not isinstance(raw, dict) or not isinstance(raw.get("classes"), list):
        return output
    for index, record in enumerate(raw["classes"]):
        if not isinstance(record, dict) or not isinstance(record.get("correlation_matrices"), dict):
            continue
        value = record["correlation_matrices"]
        names = value.get("features")
        if (
            not isinstance(names, list)
            or not 2 <= len(names) <= 128
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
        ):
            continue
        try:
            reference = np.asarray(value.get("reference"), dtype=float)
            generated = np.asarray(value.get("generated_diagnostic"), dtype=float)
        except (TypeError, ValueError):
            continue
        if any(
            m.shape != (len(names), len(names))
            or not np.isfinite(m).all()
            or (np.abs(m) > 1 + 1e-8).any()
            or not np.allclose(m, m.T, atol=1e-8)
            for m in (reference, generated)
        ):
            continue
        label = f"{record.get('class', index)} [{index + 1}]"
        for title, matrix in (
            ("Reference correlation", reference),
            ("Generated diagnostic correlation", generated),
            ("Absolute correlation difference", np.abs(reference - generated)),
        ):
            table = pd.DataFrame(matrix, columns=names)
            index_name = "feature_row"
            while index_name in names:
                index_name += "_"
            table.insert(0, index_name, names)
            output.append(
                Analysis(
                    f"{title} — {label}",
                    table,
                    index_name,
                    index_name,
                    "matrix",
                    note=(
                        "Generated collapsed dimensions use the producer's zero-association diagnostic convention, not"
                        " defined Pearson correlations."
                    ),
                )
            )
    return output
