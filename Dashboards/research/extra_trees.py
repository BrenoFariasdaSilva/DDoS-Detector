"""Extra Trees ranked-feature diagnostics."""

import numpy as np
from Dashboards.research.metric_validation import valid_metric

from Dashboards.research.contracts import Analysis


def extra_trees_analyses(frame, raw=None):
    """Retain the producer rank and selection flag; compute cumulative importance."""
    required = {"feature_name", "extra_trees_importance", "importance_rank", "selected"}
    if not required.issubset(frame.columns):
        return []
    data = frame[list(sorted(required))].copy()
    data["extra_trees_importance"], importance_valid = valid_metric(
        data["extra_trees_importance"]
    )
    data["importance_rank"], rank_valid = valid_metric(
        data["importance_rank"], counts=True
    )
    if not (importance_valid & rank_valid).all() or data.empty:
        return []
    data = data.sort_values("importance_rank")
    if (
        data.feature_name.duplicated().any()
        or data.importance_rank.duplicated().any()
        or data.importance_rank.min() < 1
        or data.extra_trees_importance.sum() > 1 + 1e-6
        or not np.isfinite(data.extra_trees_importance.sum())
    ):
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
