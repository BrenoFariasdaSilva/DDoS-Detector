"""Scientific views of producer-published Stacking statistics."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from Dashboards.research.pair_budget import bounded_pairs
from utils.stacking import statistics_analysis as stats
from utils.stacking.run_metrics import calculate_metric_statistics


def stacking_analyses(frame, raw=None):
    """Reuse the framework's cohort and repeat semantics for observations."""
    result = []
    rows = canonical_observations(frame)
    if rows:
        ranked = pd.DataFrame(stats.rankings(rows))
        result.append(
            Analysis(
                "Comparable classifier leaderboard",
                ranked,
                note="Rank is local to the framework-defined evaluation cohort; never compare ranks across cohorts.",
            )
        )
        summaries = []
        for group in stats.repeated_groups(rows).values():
            row = group["representative"]
            observations = [
                (run, stats.metric_value(value, "weighted_f1_score"))
                for run, value in group["run_rows"].items()
            ]
            values = [(run, score) for run, score in observations if score is not None]
            summary = calculate_metric_statistics(values, "higher")
            summaries.append(
                {
                    **{
                        key: row.get(key)
                        for key in (
                            "cache_family",
                            "cache_identity",
                            "model_name",
                            "feature_set",
                            "dataset",
                            "hyperparameter_mode",
                            "augmentation_ratio",
                        )
                    },
                    **summary,
                    "median": pd.Series(
                        [score for _, score in values], dtype=float
                    ).median(),
                }
            )
        result.append(
            Analysis(
                "Across-run reproducibility and 95% confidence intervals",
                pd.DataFrame(summaries),
            )
        )
        for dimension in stats.DIMENSIONS:
            pairs = bounded_pairs(rows, dimension)
            if pairs is None:
                result.append(
                    Analysis(
                        f"Comparison budget — {dimension}",
                        pd.DataFrame(
                            {
                                "status": [
                                    "Narrow cohort filters; exact candidate-pair budget exceeded"
                                ]
                            }
                        ),
                    )
                )
            if pairs:
                result.append(
                    Analysis(
                        f"Matched {dimension.replace('_', ' ').lower()} comparisons",
                        pd.DataFrame(pairs),
                        "experiment_run",
                        "delta_weighted_f1_score",
                        "scatter",
                        "candidate",
                        "Matched by the existing framework rules. Not a causal claim.",
                    )
                )
                result.append(
                    Analysis(
                        f"Matched {dimension.replace('_', ' ').lower()} summary",
                        pd.DataFrame(stats.paired_summary(pairs)),
                    )
                )
        timing = [
            name for name in stats.METRICS if name.endswith("_s") and name in frame
        ]
        if timing:
            result.append(
                Analysis(
                    "Computational time components",
                    frame[
                        [
                            column
                            for column in (
                                "cache_identity",
                                "experiment_run",
                                "model_name",
                                *timing,
                            )
                            if column in frame
                        ]
                    ],
                    note="Do not sum overlapping timing fields.",
                )
            )
    if {
        "configuration_index",
        "Weighted F1-Score Mean",
        "Weighted F1-Score 95% CI Lower",
        "Weighted F1-Score 95% CI Upper",
    }.issubset(frame.columns):
        result.append(Analysis("Published repeated-run confidence intervals", frame))
    return result
