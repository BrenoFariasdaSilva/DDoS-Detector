"""Feature selection observations and stability without loading estimator objects."""

from itertools import combinations

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import payload
from Dashboards.research.feature_payload import selected_names


def feature_sets(frame, raw=None):
    """Extract explicit selected feature names; never infer selection from ranking alone."""
    selections = {}
    if isinstance(raw, list) and raw and all(isinstance(item, str) for item in raw):
        selections["metadata"] = set(raw)
    if {"feature_name", "selected"}.issubset(frame.columns):
        return ranked_selections(frame)
    explicit = {}
    conflicts = set()
    for index, row in frame.iterrows():
        for column in (
            "top_features",
            "best_features",
            "features_list",
            "selected_features",
        ):
            names = selected_names(row.get(column), legacy=column == "features_list")
            if names:
                fields = (
                    ("dataset", "timestamp")
                    if column == "top_features"
                    else ("run_id", "pop_size")
                    if column == "features_list"
                    else ()
                )
                if fields and all(
                    key in row and pd.notna(row[key]) and str(row[key]).strip()
                    for key in fields
                ):
                    context = tuple((key, str(row[key])) for key in fields)
                    # Extra identity evidence is retained when present.
                    context += tuple(
                        (key, str(row[key]))
                        for key in ("dataset", "timestamp", "random_state")
                        if key not in fields and key in row and pd.notna(row[key])
                    )
                    if context in explicit and explicit[context] != names:
                        conflicts.add(context)
                    explicit[context] = names
                else:
                    selections[str(index)] = names
                break
    for index, (context, names) in enumerate(explicit.items()):
        if context not in conflicts:
            selections[f"selector context {index + 1}"] = names
    return selections


def ranked_selections(frame):
    """One ranked selection per persisted selector context, not per feature row."""
    keys = [
        key
        for key in (
            "dataset_path",
            "dataset",
            "timestamp",
            "run_index",
            "hyperparameters",
            "random_state",
        )
        if key in frame
    ]
    groups = (
        frame.groupby(keys, dropna=False, sort=False) if keys else [("artifact", frame)]
    )
    result = {}
    for index, (_, group) in enumerate(groups):
        flags = group.selected.astype(str).str.casefold()
        if not flags.isin({"true", "false", "1", "0"}).all():
            continue
        if group.feature_name.duplicated().any():
            continue
        names = set(group.loc[flags.isin({"true", "1"}), "feature_name"].astype(str))
        if "best_features" in group:
            declared = [selected_names(value) for value in group.best_features]
            if any(value != names for value in declared):
                continue
        if names:
            result[f"ranked selection {index + 1}"] = names
    return result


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
