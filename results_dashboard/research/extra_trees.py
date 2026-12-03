"""Extra Trees ranked-feature diagnostics."""

import pandas as pd

from results_dashboard.research.contracts import Analysis


def extra_trees_analyses(frame, raw=None):
    """Retain the producer rank and selection flag; compute cumulative importance."""
    required = {"feature_name", "extra_trees_importance", "importance_rank", "selected"}
    if not required.issubset(frame.columns):
        return []
    data = frame[list(sorted(required))].copy()
    for column in ("extra_trees_importance", "importance_rank"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(
        subset=["extra_trees_importance", "importance_rank"]
    ).sort_values("importance_rank")
    if data.feature_name.duplicated().any() or (data.extra_trees_importance < 0).any():
        return []
    data["cumulative_importance"] = data.extra_trees_importance.cumsum()
    return [
        Analysis(
            "Ranked feature importance",
            data,
            "feature_name",
            "extra_trees_importance",
            color="selected",
        ),
        Analysis(
            "Cumulative feature importance",
            data,
            "importance_rank",
            "cumulative_importance",
            "line",
        ),
    ]
