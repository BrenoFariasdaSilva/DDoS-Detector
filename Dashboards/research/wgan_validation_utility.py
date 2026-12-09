"""Read validation-only classifier comparisons from native synthetic utility reports."""

from typing import Any

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.structured import scalar_fields
from Dashboards.research.wgan_quality import quality_analyses


def validation_utility_analyses(frame, raw=None):
    """Expose comparable training arms, class metrics and fitted feature-space diagnostics."""
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != 1
        or raw.get("evaluation_population") != "real_validation"
        or not isinstance(raw.get("classifiers"), dict)
    ):
        return []
    arms: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    for model, conditions in raw["classifiers"].items():
        if not isinstance(conditions, dict):
            continue
        for condition, evidence in conditions.items():
            if not isinstance(evidence, dict):
                continue
            keys = {"classifier": model, "training condition": condition}
            arms.append(
                {
                    **keys,
                    **scalar_fields(
                        {
                            key: value
                            for key, value in evidence.items()
                            if value is None or isinstance(value, (str, int, float))
                        }
                    ),
                }
            )
            if isinstance(evidence.get("per_class"), dict):
                classes.extend(
                    {**keys, "class": label, **scalar_fields(metrics)}
                    for label, metrics in evidence["per_class"].items()
                    if isinstance(metrics, dict)
                )
    result = []
    if arms:
        arm_frame = pd.DataFrame(arms)
        result.append(Analysis("Downstream utility on real validation", arm_frame))
        for metric in ("weighted_f1", "macro_f1", "accuracy", "balanced_accuracy"):
            if metric in arm_frame:
                result.append(
                    Analysis(
                        f"Real validation — {metric}",
                        arm_frame,
                        "classifier",
                        metric,
                        "bar",
                        "training condition",
                    )
                )
    if classes:
        result.append(Analysis("Downstream validation by class", pd.DataFrame(classes)))
    feature_space = raw.get("feature_quality")
    if isinstance(feature_space, dict) and isinstance(feature_space.get("classes"), dict):
        diagnostics = [
            {"class": label, "distribution_diagnostics": entry.get("distribution")}
            for label, entry in feature_space["classes"].items()
            if isinstance(entry, dict)
        ]
        result.extend(quality_analyses(frame, {"classes": diagnostics}))
        separations = feature_space.get("between_class_centroid_separations")
        if isinstance(separations, list) and separations:
            result.append(
                Analysis(
                    "Classifier feature-space centroid separation",
                    pd.DataFrame([scalar_fields(row) for row in separations if isinstance(row, dict)]),
                )
            )
    return result
