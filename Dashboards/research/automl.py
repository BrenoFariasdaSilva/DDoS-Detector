"""Read native AutoML ensemble and individual model exports."""

from typing import Any

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.automl_history import search_history_analyses
from Dashboards.research.structured import payload
from Dashboards.research.metric_validation import valid_metric


def automl_analyses(frame, raw=None):
    """Expose composition and observed metrics without retraining models."""
    output = search_history_analyses(frame)
    configs = []
    if isinstance(raw, dict) and isinstance(raw.get("best_stacking_config"), dict):
        configs.append(("published best ensemble", raw["best_stacking_config"]))
    if "classifier_type" in frame:
        data = frame[frame.classifier_type.astype(str).str.startswith("AutoML")].copy()
        for metric in ("weighted_f1_score", "accuracy", "macro_f1_score"):
            if metric in data and "model_name" in data:
                data[metric], valid = valid_metric(data[metric])
                output.append(
                    Analysis(
                        f"AutoML observed {metric}",
                        data[valid].copy(),
                        "model_name",
                        metric,
                        "scatter",
                        "classifier_type",
                        "Published model evaluations; verify matched test populations before interpreting differences.",
                    )
                )
        for index, row in data.iterrows():
            config = payload(row.get("hyperparameters"))
            if isinstance(config, dict) and "base_learners" in config:
                configs.append((str(index), config))
    records: list[Any] = []
    for identity, config in configs:
        learners = config.get("base_learners")
        if isinstance(learners, list) and all(isinstance(name, str) for name in learners):
            records.extend(
                {
                    "observation": identity,
                    "base_learner": learner,
                    "meta_learner": config.get("meta_learner"),
                    "best_cv_f1": config.get("best_cv_f1"),
                }
                for learner in learners
            )
    if records:
        output.append(Analysis("AutoML ensemble composition", pd.DataFrame(records)))
    return output
