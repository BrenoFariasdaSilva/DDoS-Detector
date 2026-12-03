"""Analyze explicitly exported importance methods without conflating their scales."""

import numpy as np
import pandas as pd

from Dashboards.research.contracts import Analysis


def explainability_analyses(frame, raw=None):
    """Compare method ranks only on features with paired finite evidence."""
    if "feature" not in frame or frame.feature.duplicated().any():
        return []
    methods = [
        name
        for name in (
            "shap_importance",
            "permutation_importance_mean",
            "model_importance",
        )
        if name in frame
    ]
    if not methods:
        return []
    data = frame[["feature", *methods]].copy()
    data[methods] = (
        data[methods]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    output = [
        Analysis(
            f"Feature importance — {metric}",
            data.dropna(subset=[metric]),
            "feature",
            metric,
            note="Method-specific scale; not directly comparable across methods.",
        )
        for metric in methods
    ]
    if len(methods) > 1:
        correlations = data[methods].corr(method="spearman", min_periods=3)
        output.append(
            Analysis(
                "Importance rank agreement (Spearman)",
                correlations.rename_axis("method").reset_index(),
            )
        )
    return output
