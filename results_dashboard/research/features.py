"""Feature selection observations and stability without loading estimator objects."""

from itertools import combinations

import pandas as pd

from results_dashboard.research.contracts import Analysis
from results_dashboard.research.structured import payload


def feature_sets(frame, raw=None):
    """Extract explicit selected feature names; never infer selection from ranking alone."""
    selections = {}
    if isinstance(raw, list) and raw and all(isinstance(item, str) for item in raw):
        selections["metadata"] = set(raw)
    for index, row in frame.iterrows():
        for column in (
            "top_features",
            "best_features",
            "features_list",
            "selected_features",
        ):
            value = payload(row.get(column))
            if (
                isinstance(value, list)
                and value
                and all(isinstance(item, str) for item in value)
            ):
                selections[str(index)] = set(value)
                break
    if {"feature_name", "selected"}.issubset(frame.columns):
        selected = frame[frame.selected.astype(str).str.casefold().isin({"true", "1"})]
        if not selected.empty:
            selections["ranked artifact"] = set(selected.feature_name.astype(str))
    return selections


def agreement(selections):
    """Return pairwise Jaccard similarity with intersection and union sizes."""
    return pd.DataFrame(
        [
            {
                "left": left,
                "right": right,
                "intersection": len(a & b),
                "union": len(a | b),
                "jaccard": len(a & b) / len(a | b),
            }
            for (left, a), (right, b) in combinations(selections.items(), 2)
            if a | b
        ]
    )


def feature_analyses(frame, raw=None):
    """Analyze feature frequency, overlap and explicit RFE rankings."""
    selections = feature_sets(frame, raw)
    result = []
    if selections:
        counts = pd.Series(
            [feature for names in selections.values() for feature in sorted(names)]
        ).value_counts()
        frequency = counts.rename_axis("feature").reset_index(name="selections")
        frequency["frequency"] = frequency.selections / len(selections)
        result.append(
            Analysis(
                "Feature selection frequency",
                frequency,
                "feature",
                "frequency",
                note="Denominator: explicit selection records in this artifact, not necessarily independent runs.",
            )
        )
        if len(selections) <= 200:
            result.append(
                Analysis("Feature selection agreement", agreement(selections))
            )
    rankings = []
    for index, row in frame.iterrows():
        ranks = payload(row.get("rfe_ranking"))
        if isinstance(ranks, dict):
            for feature, rank in ranks.items():
                if isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1:
                    rankings.append(
                        {
                            "observation": str(index),
                            "feature": feature,
                            "rank": rank,
                            "selected": rank == 1,
                        }
                    )
    if rankings:
        result.append(
            Analysis(
                "RFE feature rankings",
                pd.DataFrame(rankings),
                "feature",
                "rank",
                color="observation",
            )
        )
    return result
