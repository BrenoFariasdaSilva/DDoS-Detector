"""Exact classifier execution shared by orchestration entry points.

Concrete estimator objects are never wrapped or subclassed, so sklearn clone,
model identity, native validation and serialized artifact types stay intact.
"""
from copy import deepcopy
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from classifiers import knn, random_forest


def hpo_owner_config(config: dict | None, *, exclusive: bool) -> dict:
    """Resolve operational settings without importing stacking or mutating YAML.

    HPO owns its own scheduler. Stacking feature-worker settings do not describe
    that scheduler; its actual exclusive/parallel state is supplied by callers.
    """
    source = config or {}
    settings = deepcopy(source.get("stacking", {}))
    overrides = source.get("hyperparameters_optimization", {}).get(
        "classifier_performance", {}
    )
    for section, values in overrides.items():
        if not isinstance(values, dict):
            raise ValueError(f"HPO classifier_performance.{section} must be a mapping")
        settings.setdefault(section, {}).update(values)
    return {
        "stacking": settings,
        "evaluation": {
            "n_jobs": 1 if exclusive else 2,
            "feature_extraction_n_jobs": 1,
            "feature_set_workers": {},
        },
    }


def predict_estimator(
    model: Any, X: Any, config: dict | None = None, method: str = "predict", *,
    cancellation_check=None,
) -> Any:
    """Use the classifier's existing guarded exact path, or its native API."""
    if type(model) is RandomForestClassifier:
        return random_forest.predict_exact(
            model, X, config, method, cancellation_check=cancellation_check,
        )
    if type(model) is KNeighborsClassifier:
        return knn.predict_exact(model, X, config, method)
    return getattr(model, method)(X)
