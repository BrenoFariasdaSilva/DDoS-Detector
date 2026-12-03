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


def paired_tests(pairs, metric="weighted_f1_score"):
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
        values = [(row["experiment_run"], row.get(f"delta_{metric}")) for row in rows]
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
        nonzero = [value for value in deltas if value != 0]
        ranks = scipy_stats.rankdata([abs(value) for value in nonzero])
        rank_total = sum(ranks)
        rank_biserial = (
            sum(rank if value > 0 else -rank for rank, value in zip(ranks, nonzero))
            / rank_total
            if rank_total
            else None
        )
        result.append(
            {
                **dict(zip(fields, key)),
                "metric": metric,
                "matched_runs": len(deltas),
                "rank_biserial": rank_biserial,
                "shapiro_p": float(scipy_stats.shapiro(deltas).pvalue)
                if 3 <= len(deltas) <= 5000 and sd > 0
                else None,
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
                result.append(
                    Analysis(
                        f"Test budget — {dimension}",
                        pd.DataFrame(
                            {
                                "status": [
                                    "Narrow cohort filters; exact candidate-pair budget exceeded"
                                ]
                            }
                        ),
                    )
                )
                continue
            for metric in stats.METRICS:
                table = paired_tests(pairs, metric)
                if not table.empty:
                    result.append(
                        Analysis(
                            f"Matched tests — {dimension}: {metric}",
                            table,
                            note="Exploratory two-sided tests on matched differences. Independence is not established by run labels. Holm correction is per metric, test and dimension. Shapiro is a limited diagnostic, not proof of normality.",
                        )
                    )
    return result
