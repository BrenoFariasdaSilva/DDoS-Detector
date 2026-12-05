"""Read RFE fold-level observations without inferring intermediate fit results."""

from typing import Any

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number
from utils.rfe_dashboard import METRICS


def fold_analyses(frame, raw=None):
    if not isinstance(raw, dict) or raw.get("schema_version") != 1 or "folds" not in raw:
        return []
    features, folds = raw.get("feature_names"), raw.get("folds")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(name, str) for name in features)
        or len(set(features)) != len(features)
        or not isinstance(folds, list)
        or not folds
        or len(folds) != raw.get("fold_count")
        or len(folds) * len(features) > 100000
    ):
        raise ValueError("Invalid or excessive RFE fold evidence")
    selections: list[Any]
    rows, selections = [], []
    for index, fold in enumerate(folds, 1):
        if not isinstance(fold, dict) or fold.get("fold") != index:
            raise ValueError("Ambiguous RFE fold identity")
        ranking, support = fold.get("ranking"), fold.get("support")
        if (
            not isinstance(ranking, list)
            or not isinstance(support, list)
            or len(ranking) != len(features)
            or len(support) != len(features)
            or any(type(value) is not int or value < 1 for value in ranking)
            or any(type(value) is not int or value not in (0, 1) for value in support)
            or any((rank == 1) != bool(chosen) for rank, chosen in zip(ranking, support))
        ):
            raise ValueError("Invalid RFE fold ranks or supports")
        metrics = {name: metric_number(name, fold.get(name)) for name in METRICS}
        rows.append({"fold": index, "selected_count": sum(support), **metrics})
        selections.extend(
            {"fold": index, "feature_name": name, "rank": rank, "selected": chosen}
            for name, rank, chosen in zip(features, ranking, support)
        )
    data = pd.DataFrame(rows)
    selection = pd.DataFrame(selections)
    stats = (
        selection.groupby("feature_name")
        .agg(
            mean_rank=("rank", "mean"),
            rank_sd=("rank", "std"),
            selected_fraction=("selected", "mean"),
        )
        .reset_index()
    )
    note = (
        "Folds of one CV execution, not independent experiment seeds; scores refer to the final selected subset in each"
        " fold, not intermediate elimination steps."
    )
    return [
        Analysis("RFE completed fold metrics", data, note=note),
        Analysis(
            "RFE observed fold weighted F1",
            data,
            "fold",
            "weighted_f1_score",
            "scatter",
            note=note,
        ),
        Analysis(
            "RFE fold training time",
            data,
            "fold",
            "training_time_s",
            "scatter",
            note=note,
        ),
        Analysis(
            "RFE feature ranking and selection variability across folds",
            stats,
            "feature_name",
            "selected_fraction",
            note=note,
        ),
    ]
