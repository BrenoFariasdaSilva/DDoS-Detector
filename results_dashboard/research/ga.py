"""GA histories and persisted fitness-mask analytics."""

import pandas as pd

from results_dashboard.research.contracts import Analysis

HISTORY_FIELDS = (
    "best_f1",
    "best_features",
    "avg_f1",
    "avg_features",
    "pareto_size",
    "hypervolume",
    "diversity",
)


def ga_analyses(frame, raw=None):
    """Plot independently recorded histories; never interpolate missing generations."""
    result = []
    if isinstance(raw, dict):
        history = raw.get("history_data", raw)
        if isinstance(history, dict):
            for metric in HISTORY_FIELDS:
                values = history.get(metric)
                if isinstance(values, list) and values:
                    data = pd.DataFrame(
                        {
                            "generation": range(1, len(values) + 1),
                            metric: pd.to_numeric(pd.Series(values), errors="coerce"),
                        }
                    )
                    result.append(
                        Analysis(
                            f"GA generation history — {metric}",
                            data,
                            "generation",
                            metric,
                            "line",
                        )
                    )
    if {"run_id", "best_f1_final"}.issubset(frame.columns):
        data = frame.copy()
        for metric in (
            "best_f1_final",
            "avg_population_f1",
            "hypervolume_final",
            "pareto_size_final",
            "convergence_gen",
            "n_features",
        ):
            if metric in data:
                data[metric] = pd.to_numeric(data[metric], errors="coerce")
                result.append(
                    Analysis(
                        f"GA final run comparison — {metric}",
                        data.copy(),
                        "run_id",
                        metric,
                        "scatter",
                        "pop_size" if "pop_size" in data else None,
                    )
                )
    if {"mask", "selected_count"}.issubset(frame.columns):
        result.append(
            Analysis(
                "Persisted evaluated masks",
                frame,
                note="Rows are cached evaluations, not generation membership or pending work.",
            )
        )
        counts = (
            frame.selected_count.value_counts()
            .sort_index()
            .rename_axis("selected_count")
            .reset_index(name="cached_masks")
        )
        result.append(
            Analysis(
                "Cached masks by selected feature count",
                counts,
                "selected_count",
                "cached_masks",
            )
        )
    return result
