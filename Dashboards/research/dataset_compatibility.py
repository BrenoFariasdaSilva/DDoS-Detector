"""Interpret the descriptor producer's pairwise feature compatibility counts."""

import pandas as pd

from Dashboards.research.contracts import Analysis


def compatibility_analyses(frame, raw=None):
    """Compute union counts and Jaccard overlap from exact reported set sizes."""
    fields = ["N Common Features", "N Extra Features in A", "N Extra Features in B"]
    if not {"Dataset A", "Dataset B", *fields}.issubset(frame.columns):
        return []
    data = frame.copy()
    data[fields] = data[fields].apply(pd.to_numeric, errors="coerce")
    data = data[
        data[fields].notna().all(axis=1)
        & (data[fields] >= 0).all(axis=1)
        & (data[fields] % 1 == 0).all(axis=1)
    ].copy()
    data["union_features"] = data[fields].sum(axis=1)
    data["jaccard"] = data[fields[0]] / data.union_features.where(
        data.union_features > 0
    )
    data["pair"] = data["Dataset A"].astype(str) + " / " + data["Dataset B"].astype(str)
    return [
        Analysis("Dataset feature compatibility", data, "pair", "jaccard"),
        Analysis(
            "Dataset feature union and intersection", data, "pair", "union_features"
        ),
    ]
