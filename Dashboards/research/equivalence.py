"""Paired equivalence testing with a user-declared scientific margin."""

from typing import Any

from collections import defaultdict
import math
from statistics import mean, stdev

import pandas as pd
from scipy.stats import t

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from Dashboards.research.pair_budget import bounded_pairs
from Dashboards.research.statistical import holm
from utils.stacking import statistics_analysis as stats


def tost(deltas, margin, alpha=0.05):
    """Two one-sided paired t-tests; constant differences remain unavailable."""
    if not math.isfinite(margin) or margin <= 0 or not 0 < alpha < 0.5:
        raise ValueError("Positive finite equivalence margin and valid alpha required")
    if len(deltas) < 3 or not all(math.isfinite(value) for value in deltas):
        return None
    n = len(deltas)
    center, sd = mean(deltas), stdev(deltas)
    if sd <= 0:
        return None
    se = sd / math.sqrt(n)
    lower_p = float(t.sf((center + margin) / se, n - 1))
    upper_p = float(t.cdf((center - margin) / se, n - 1))
    half = float(t.ppf(1 - alpha, n - 1) * se)
    return {
        "matched_runs": n,
        "mean_delta": center,
        "margin": margin,
        "alpha": alpha,
        "ci_lower": center - half,
        "ci_upper": center + half,
        "confidence": 1 - 2 * alpha,
        "p_lower": lower_p,
        "p_upper": upper_p,
        "p_tost": max(lower_p, upper_p),
    }


def equivalence_analyses(frame, dimension, metric, margin, alpha):
    if dimension not in stats.DIMENSIONS or metric not in stats.METRICS:
        raise ValueError("Unsupported comparison dimension or metric")
    rows = canonical_observations(frame)
    if len(rows) != len(frame):
        raise ValueError("Invalid canonical observations")
    pairs = bounded_pairs(rows, dimension)
    if pairs is None:
        raise ValueError("Narrow filters: exact comparison budget exceeded")
    keys = (
        "cache_family",
        "dataset",
        "execution_mode",
        "cv_method",
        "n_samples_test",
        "attack_scope",
        "baseline_identity",
        "candidate_identity",
    )
    groups: defaultdict[Any, Any] = defaultdict(dict)
    duplicate = set()
    for pair in pairs:
        key = tuple(pair.get(name) for name in keys)
        run = pair["experiment_run"]
        if run in groups[key]:
            duplicate.add(key)
        groups[key][run] = pair.get(f"delta_{metric}")
    records = []
    for key, group in groups.items():
        if key in duplicate or any(value is None for value in group.values()):
            continue
        result = tost(list(group.values()), margin, alpha)
        if result is not None:
            records.append({**dict(zip(keys, key)), **result})
    for record, p in zip(records, holm([record["p_tost"] for record in records])):
        record["p_holm"] = p
        record["equivalence_supported_holm"] = p < alpha
    return [
        Analysis(
            f"Paired equivalence (TOST) — {dimension}: {metric}",
            pd.DataFrame(records),
            note=(
                "Declare margin before inspecting results. Paired t assumptions and independent runs are required. Holm"
                " controls the displayed family; an inconclusive result is not evidence of non-equivalence."
            ),
        )
    ]
