"""Compare RFE rankings only across distinct explicit execution contexts."""

from itertools import combinations

import pandas as pd
from scipy.stats import spearmanr

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import payload


def ranking_stability_analyses(frame, raw=None):
    """Use dataset, timestamp and exact rank payload; collapse repeated evaluation rows."""
    if not {"dataset", "timestamp", "rfe_ranking"}.issubset(frame.columns):
        return []
    records = []
    for dataset, group in frame.groupby("dataset"):
        rankings = {}
        for timestamp, members in group.groupby("timestamp"):
            values = [payload(item) for item in members.rfe_ranking]
            if not values or any(not isinstance(value, dict) or value != values[0] for value in values):
                continue
            if all(type(rank) is int and rank >= 1 for rank in values[0].values()):
                rankings[timestamp] = values[0]
        if len(rankings) > 200:
            continue
        for (left, a), (right, b) in combinations(rankings.items(), 2):
            names = sorted(a.keys() & b.keys())
            if set(a) != set(b) or len(names) < 3:
                continue
            aa, bb = [a[name] for name in names], [b[name] for name in names]
            if len(set(aa)) < 2 or len(set(bb)) < 2:
                continue
            records.append(
                {
                    "dataset": dataset,
                    "left": left,
                    "right": right,
                    "features": len(names),
                    "spearman": float(spearmanr(aa, bb).statistic),
                }
            )
    return (
        [
            Analysis(
                "RFE ranking stability",
                pd.DataFrame(records),
                note=(
                    "Distinct recorded timestamps, same dataset and feature universe; timestamps are not proof of"
                    " independent seeds."
                ),
            )
        ]
        if records
        else []
    )
