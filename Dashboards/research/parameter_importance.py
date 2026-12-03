"""Descriptive between-level objective variance for replicated parameter values."""

import pandas as pd


def parameter_effects(table):
    """Estimate unadjusted eta squared only when every level has replication."""
    records = []
    for parameter, group in table.groupby("parameter"):
        levels = group.groupby("value").f1_score
        counts = levels.count()
        if len(counts) < 2 or (counts < 2).any():
            continue
        grand = group.f1_score.mean()
        total = ((group.f1_score - grand) ** 2).sum()
        if total <= 0:
            continue
        between = (counts * (levels.mean() - grand) ** 2).sum()
        records.append(
            {
                "parameter": parameter,
                "eta_squared": float(between / total),
                "observations": len(group),
                "levels": len(counts),
            }
        )
    return pd.DataFrame(records)
