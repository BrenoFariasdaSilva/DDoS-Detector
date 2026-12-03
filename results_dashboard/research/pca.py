"""PCA variance and dimensionality analyses using explicitly persisted metadata."""

import pandas as pd

from results_dashboard.research.contracts import Analysis


def pca_analyses(frame, raw=None):
    """Distinguish total variance per fitted configuration from a component scree plot."""
    result = []
    if {"n_components", "explained_variance"}.issubset(frame.columns):
        data = frame.copy()
        for column in (
            "n_components",
            "explained_variance",
            "test_f1_score",
            "feature_extraction_time_s",
        ):
            if column in data:
                data[column] = pd.to_numeric(data[column], errors="coerce")
        result.append(
            Analysis(
                "Total explained variance by fitted dimensionality",
                data,
                "n_components",
                "explained_variance",
                "scatter",
                note="Each point is a fitted configuration, not an individual principal component.",
            )
        )
        for metric in ("test_f1_score", "feature_extraction_time_s"):
            if metric in data:
                result.append(
                    Analysis(
                        f"Dimensionality versus {metric}",
                        data,
                        "n_components",
                        metric,
                        "scatter",
                    )
                )
    if isinstance(raw, dict) and isinstance(raw.get("explained_variance_ratio"), list):
        values = pd.to_numeric(
            pd.Series(raw["explained_variance_ratio"]), errors="coerce"
        )
        if (
            values.notna().all()
            and values.between(0, 1).all()
            and values.sum() <= 1.000001
        ):
            data = pd.DataFrame(
                {
                    "component": range(1, len(values) + 1),
                    "variance_ratio": values,
                    "cumulative_variance": values.cumsum(),
                }
            )
            result.extend(
                [
                    Analysis("PCA scree plot", data, "component", "variance_ratio"),
                    Analysis(
                        "Cumulative component variance",
                        data,
                        "component",
                        "cumulative_variance",
                        "line",
                    ),
                ]
            )
    return result
