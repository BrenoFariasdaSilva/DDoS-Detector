"""Compare explicit Extra Trees ranking snapshots without pooling incompatible runs."""

from itertools import combinations

import pandas as pd
from scipy.stats import spearmanr

from Dashboards.research.contracts import Analysis
from Dashboards.research.extra_trees import extra_trees_analyses


def importance_stability(frames):
    """Compare selected full rankings in an explicitly chosen shared feature universe."""
    if not 2 <= len(frames) <= 8:
        raise ValueError("Select two to eight ranked artifacts")
    records = []
    rankings = {}
    for source, frame in frames.items():
        views = extra_trees_analyses(frame)
        if not views:
            raise ValueError(f"Invalid or multi-context ranking: {source}")
        data = views[0].frame
        if set(data.importance_rank) != set(range(1, len(data) + 1)):
            raise ValueError("Ranking is incomplete")
        if not (
            abs(data.extra_trees_importance.sum() - 1) <= 1e-6
            or data.extra_trees_importance.sum() == 0
        ):
            raise ValueError("Ranking importance total is incomplete")
        rankings[source] = data.set_index("feature_name").extra_trees_importance
        records.append(data.assign(source_artifact=source))
    if any(
        set(rank.index) != set(next(iter(rankings.values())).index)
        for rank in rankings.values()
    ):
        raise ValueError("Feature universes differ")
    observations = pd.concat(records, ignore_index=True)
    summary = (
        observations.groupby("feature_name")
        .extra_trees_importance.agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    pairs = []
    for (left, a), (right, b) in combinations(rankings.items(), 2):
        if a.nunique() > 1 and b.nunique() > 1:
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "spearman": float(spearmanr(a, b.reindex(a.index)).statistic),
                }
            )
    note = "Explicitly selected snapshots; verify matching source, preprocessing, parameters and independence. Different filenames do not prove independent seeds."
    return [
        Analysis(
            "Feature importance variability",
            summary,
            "feature_name",
            "mean",
            "scatter",
            note=note,
        ),
        Analysis(
            "Selected ranking importance observations",
            observations,
            "feature_name",
            "extra_trees_importance",
            "box",
            note=note,
        ),
        Analysis(
            "Pairwise importance ranking agreement", pd.DataFrame(pairs), note=note
        ),
    ]


def selection_size_analyses(frame, raw=None):
    """Use recorded final selector sizes and metrics; never infer intermediate RFE fits."""
    from Dashboards.research.feature_payload import selected_names
    from Dashboards.research.metric_validation import metric_number

    rows = []
    if "top_features" not in frame:
        return []
    for row in frame.to_dict("records"):
        names = selected_names(row.get("top_features"))
        if not names:
            continue
        record = {
            key: row.get(key)
            for key in ("dataset", "timestamp", "model", "cv_method", "hyperparameters")
        }
        record["selected_count"] = len(names)
        for key in (
            "test_f1_score",
            "cv_f1_score",
            "feature_extraction_time_s",
            "training_time_s",
        ):
            record[key] = metric_number(key, row.get(key))
        rows.append(record)
    data = pd.DataFrame(rows)
    if data.empty:
        return []
    return [
        Analysis(
            f"Recorded RFE final subset — {key}",
            data.dropna(subset=[key]),
            "selected_count",
            key,
            "scatter",
            "model",
            "Final persisted subset observations, not an elimination-stage curve or a controlled size experiment.",
        )
        for key in (
            "test_f1_score",
            "cv_f1_score",
            "feature_extraction_time_s",
            "training_time_s",
        )
        if data[key].notna().any()
    ]
