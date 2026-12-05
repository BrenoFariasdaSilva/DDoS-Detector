"""Exact classifier execution shared by orchestration entry points.

Concrete estimator objects are never wrapped or subclassed, so sklearn clone,
model identity, native validation and serialized artifact types stay intact.
"""

from collections.abc import Mapping
from copy import deepcopy
import multiprocessing
import threading
from typing import Any

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from classifiers import gradient_boosting, knn, random_forest


def hpo_owner_config(config: dict | None, *, exclusive: bool) -> dict:
    """Resolve operational settings without importing stacking or mutating YAML.

    HPO owns its own scheduler. Stacking feature-worker settings do not describe
    that scheduler; its actual exclusive/parallel state is supplied by callers.
    """
    source = config or {}
    exclusive = (
        exclusive and threading.current_thread() is threading.main_thread() and multiprocessing.parent_process() is None
    )
    settings = deepcopy(source.get("stacking", {}))
    overrides = source.get("hyperparameters_optimization", {}).get("classifier_performance", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("HPO classifier_performance must be a mapping")
    allowed = {"knn_performance", "random_forest_performance", "gradient_boosting_performance"}
    for section, values in overrides.items():
        if section not in allowed:
            raise ValueError(f"Unknown HPO classifier_performance section {section!r}")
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
    model: Any,
    X: Any,
    config: dict | None = None,
    method: str = "predict",
    *,
    cancellation_check=None,
) -> Any:
    """Use the classifier's existing guarded exact path, or its native API."""
    if type(model) is GradientBoostingClassifier:
        return gradient_boosting.predict_exact(
            model,
            X,
            config,
            method,
            cancellation_check=cancellation_check,
        )
    if type(model) is RandomForestClassifier:
        return random_forest.predict_exact(
            model,
            X,
            config,
            method,
            cancellation_check=cancellation_check,
        )
    if type(model) is KNeighborsClassifier:
        return knn.predict_exact(model, X, config, method)
    return getattr(model, method)(X)


def fit_estimator(model, X, y, config=None, *, options=None, fit=None, audit=None):
    """Run a native fit, with the guarded exact GB stage scheduler when eligible.

    ``fit`` may be an orchestration-owned callable (e.g. Pipeline.fit). Its
    output and errors are passed through unchanged; no estimator is replaced.
    """
    options = dict(options or {})
    if fit is None:

        def fit(estimator, features, labels, fit_options):
            return estimator.fit(features, labels, **fit_options)

    if type(model) is GradientBoostingClassifier:
        return gradient_boosting.fit_exact(model, X, y, options, fit, config, audit=audit)
    return fit(model, X, y, options)


def fit_pipeline(pipeline, X, y, config=None, *, audit=None):
    """Keep Pipeline.fit's preprocessing, routing and fitted state unchanged."""
    model = pipeline.steps[-1][1]
    if type(model) is not GradientBoostingClassifier:
        return pipeline.fit(X, y)

    def fit(estimator, features, labels, options):
        return pipeline.fit(
            features, labels, **{f"{pipeline.steps[-1][0]}__{key}": value for key, value in options.items()}
        )

    return fit_estimator(model, X, y, config, fit=fit, audit=audit)
