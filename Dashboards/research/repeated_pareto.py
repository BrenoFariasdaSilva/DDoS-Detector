"""Across-run Pareto fronts with exactly matched run coverage."""

from collections import defaultdict
from statistics import mean

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from Dashboards.research.pareto import nondominated
from utils.stacking import statistics_analysis as stats
from utils.stacking.run_metrics import calculate_metric_statistics


def repeated_pareto_analyses(frame, raw=None):
    """Compare mean costs and quality only with identical valid run sets."""
    rows = canonical_observations(frame)
    groups = stats.repeated_groups(rows)
    output = []
    for metric in ("weighted_f1_score", "accuracy", "macro_f1_score"):
        cohorts = defaultdict(list)
        for group in groups.values():
            row = group["representative"]
            scope = stats.factor_key(row, "Classifiers")
            if scope is None:
                continue
            paired = [
                (run, cost, score)
                for run, item in group["run_rows"].items()
                if (cost := stats.metric_value(item, "elapsed_time_s")) is not None
                and (score := stats.metric_value(item, metric)) is not None
            ]
            if len(paired) < 2:
                continue
            runs = tuple(sorted(run for run, _, _ in paired))
            summary = calculate_metric_statistics(
                [(run, score) for run, _, score in paired], "higher"
            )
            cohorts[(scope[1:], runs)].append(
                {
                    "configuration": row["cache_identity"],
                    "mean_cost": mean(cost for _, cost, _ in paired),
                    "mean_quality": summary["Mean"],
                    "quality_ci_lower": summary["95% CI Lower"],
                    "quality_ci_upper": summary["95% CI Upper"],
                    "runs": str(runs),
                }
            )
        for index, records in enumerate(cohorts.values(), 1):
            if len(records) < 2:
                continue
            data = pd.DataFrame(records)
            data["pareto_optimal"] = nondominated(data.mean_cost, data.mean_quality)
            output.append(
                Analysis(
                    f"Repeated-run Pareto — {metric}, cohort {index}",
                    data,
                    "mean_cost",
                    "mean_quality",
                    "scatter",
                    "pareto_optimal",
                    "Identical observed run coverage; confidence intervals do not establish dominance under uncertainty.",
                )
            )
    return output
