"""Descriptive metric relationships within one explicit observation cohort."""

import math
from itertools import combinations

import pandas as pd
from scipy.stats import pearsonr, spearmanr, t

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def metric_relationships(frame, metrics, confidence=0.95):
    """Use pairwise complete valid rows; no implied causal or significance claims."""
    if (
        not 0.5 < confidence < 1
        or not 1 <= len(metrics) <= 12
        or not set(metrics).issubset(frame.columns)
    ):
        raise ValueError("Invalid metric or confidence selection")
    data = pd.DataFrame(
        {
            metric: frame[metric]
            .map(lambda value: metric_number(metric, value))
            .astype(float)
            for metric in metrics
        }
    )
    summaries = []
    for metric in metrics:
        observed = data[metric].dropna()
        n = len(observed)
        mean = observed.mean() if n else None
        half = (
            float(
                t.ppf((1 + confidence) / 2, n - 1) * observed.std(ddof=1) / math.sqrt(n)
            )
            if n > 1
            else None
        )
        summaries.append(
            {
                "metric": metric,
                "observations": n,
                "mean": mean,
                "confidence": confidence,
                "ci_lower": mean - half if half is not None else None,
                "ci_upper": mean + half if half is not None else None,
            }
        )
    rows = []
    for x, y in combinations(metrics, 2):
        matched = data[[x, y]].dropna()
        if len(matched) < 3 or matched[x].nunique() < 2 or matched[y].nunique() < 2:
            continue
        rows.append(
            {
                "left": x,
                "right": y,
                "pair_count": len(matched),
                "pearson": float(pearsonr(matched[x], matched[y]).statistic),
                "spearman": float(spearmanr(matched[x], matched[y]).statistic),
            }
        )
    return [
        Analysis(
            "Selected confidence intervals",
            pd.DataFrame(summaries),
            "metric",
            "mean",
            "scatter",
            note="Student t intervals require independent observations and appropriate sampling; verify cohort and assumptions.",
        ),
        Analysis(
            "Descriptive Pearson and Spearman correlations",
            pd.DataFrame(rows),
            note="Pairwise complete observations; correlations do not imply causation or independent runs.",
        ),
    ]
