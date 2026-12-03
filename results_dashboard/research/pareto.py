"""Exact two-objective non-dominance in comparable cohorts."""

import math

import pandas as pd

from results_dashboard.research.contracts import Analysis
from results_dashboard.research.identity import canonical_observations
from utils.stacking import statistics_analysis as stats


def nondominated(cost, quality):
    """Mark finite points minimizing cost and maximizing quality, retaining ties."""
    points = [
        (i, float(x), float(y))
        for i, (x, y) in enumerate(zip(cost, quality))
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    result = [False] * len(cost)
    best = -math.inf
    for x in sorted({item[1] for item in points}):
        group = [(i, y) for i, current, y in points if current == x]
        highest = max(y for _, y in group)
        if highest > best:
            for i, y in group:
                result[i] = y == highest
            best = highest
    return result


def pareto_analyses(frame, raw=None):
    """Compute frontiers only within a framework-defined classifier cohort."""
    groups = {}
    for row in canonical_observations(frame):
        key = stats.factor_key(row, "Classifiers")
        if key is not None:
            groups.setdefault(key, []).append(row)
    result = []
    for index, group in enumerate(groups.values()):
        data = pd.DataFrame(group)
        if "elapsed_time_s" not in data:
            continue
        for metric in ("weighted_f1_score", "accuracy"):
            if metric not in data:
                continue
            selected = data.copy()
            for column in ("elapsed_time_s", metric):
                selected[column] = pd.to_numeric(selected[column], errors="coerce")
            selected = selected[
                selected[metric].between(0, 1) & (selected.elapsed_time_s >= 0)
            ].dropna(subset=["elapsed_time_s"])
            selected["pareto_optimal"] = nondominated(
                selected.elapsed_time_s.tolist(), selected[metric].tolist()
            )
            result.append(
                Analysis(
                    f"Runtime versus {metric} Pareto frontier — cohort {index + 1}",
                    selected,
                    "elapsed_time_s",
                    metric,
                    "scatter",
                    "pareto_optimal",
                )
            )
    return result
