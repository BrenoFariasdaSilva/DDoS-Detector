"""Metric-specific repeated-run research summaries and matched Pareto cohorts."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from utils.stacking import statistics_analysis as stats
from utils.stacking.run_metrics import calculate_metric_statistics


def repeated_analyses(frame, raw=None):
    """Summarize all valid persisted metrics within canonical repeated groups."""
    groups = stats.repeated_groups(canonical_observations(frame))
    output = []
    for metric in stats.METRICS:
        records = []
        for group in groups.values():
            row = group["representative"]
            observations = [
                (run, value)
                for run, item in group["run_rows"].items()
                if (value := stats.metric_value(item, metric)) is not None
            ]
            if not observations:
                continue
            summary = calculate_metric_statistics(
                observations, stats.DIRECTIONS[metric]
            )
            records.append(
                {
                    "configuration": row["cache_identity"],
                    "dataset": row["dataset"],
                    "cache_family": row["cache_family"],
                    "model_name": row.get("model_name"),
                    "cv_method": row["cv_method"],
                    "n_samples_test": row["n_samples_test"],
                    **summary,
                    "Median": pd.Series([value for _, value in observations]).median(),
                }
            )
        if records:
            output.append(
                Analysis(
                    f"Repeated runs — {metric}",
                    pd.DataFrame(records),
                    "configuration",
                    "Mean",
                    "scatter",
                    note="Configuration summaries, not a pooled leaderboard. Confidence bounds are per configuration.",
                )
            )
    return output
