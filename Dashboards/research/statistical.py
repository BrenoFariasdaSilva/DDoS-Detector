"""Inferential statistics on exact matched contrasts, not pooled heterogeneous rows."""

import math
from collections import defaultdict
from statistics import mean, stdev

import pandas as pd
from scipy import stats as scipy_stats

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from Dashboards.research.pair_budget import bounded_pairs
from utils.stacking import statistics_analysis as stats


def holm(pvalues):
    """Holm family-wise adjustment, preserving original ordering."""
    adjusted = [None] * len(pvalues)
    valid = sorted(
        (value, index)
        for index, value in enumerate(pvalues)
        if value is not None and math.isfinite(value)
    )
    previous = 0.0
    for rank, (value, index) in enumerate(valid):
        previous = max(previous, min(1.0, (len(valid) - rank) * value))
        adjusted[index] = previous
    return adjusted


def paired_tests(pairs):
    """Test exact contrasts across distinct runs; report unavailable tests explicitly."""
    groups = defaultdict(list)
    fields = (
        "cache_family",
        "dataset",
        "execution_mode",
        "cv_method",
        "n_samples_test",
        "attack_scope",
        "baseline_identity",
        "candidate_identity",
    )
    for row in pairs:
        groups[tuple(row.get(key) for key in fields)].append(row)
    result = []
    for key, rows in groups.items():
        values = [
            (row["experiment_run"], row.get("delta_weighted_f1_score")) for row in rows
        ]
        valid = [
            (run, value)
            for run, value in values
            if value is not None and math.isfinite(value)
        ]
        if len({run for run, _ in valid}) != len(valid) or len(valid) < 2:
            continue
        deltas = [value for _, value in valid]
        sd = stdev(deltas)
        t_p = float(scipy_stats.ttest_1samp(deltas, 0).pvalue) if sd > 0 else None
        w_p = float(scipy_stats.wilcoxon(deltas).pvalue) if any(deltas) else None
        result.append(
            {
                **dict(zip(fields, key)),
                "matched_runs": len(deltas),
                "mean_delta": mean(deltas),
                "cohen_dz": mean(deltas) / sd if sd > 0 else None,
                "paired_t_p": t_p,
                "wilcoxon_p": w_p,
            }
        )
    for key in ("paired_t_p", "wilcoxon_p"):
        for row, adjusted in zip(result, holm([row[key] for row in result])):
            row[f"{key}_holm"] = adjusted
    return pd.DataFrame(result)


def statistical_analyses(frame, raw=None):
    """Produce one test family per comparison dimension using existing matching."""
    rows = canonical_observations(frame)
    result = []
    if rows:
        for dimension in stats.DIMENSIONS:
            pairs = bounded_pairs(rows, dimension)
            if pairs is None:
                result.append(Analysis(f"Test budget — {dimension}",
                    pd.DataFrame({"status": ["Narrow cohort filters; exact candidate-pair budget exceeded"]})))
                continue
            table = paired_tests(pairs)
            if not table.empty:
                result.append(
                    Analysis(
                        f"Matched tests — {dimension}",
                        table,
                        note="Exploratory two-sided tests on weighted F1 differences. Independent matched runs and appropriate distribution assumptions are required. Holm correction is per test and dimension in this artifact.",
                    )
                )
    return result
