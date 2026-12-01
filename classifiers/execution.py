"""Exact classifier execution shared by orchestration entry points.

Concrete estimator objects are never wrapped or subclassed, so sklearn clone,
model identity, native validation and serialized artifact types stay intact.
"""
from copy import deepcopy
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
    if type(model) is GradientBoostingClassifier:
        return gradient_boosting.predict_exact(
            model, X, config, method, cancellation_check=cancellation_check,
        )
    if type(model) is RandomForestClassifier:
        return random_forest.predict_exact(
            model, X, config, method, cancellation_check=cancellation_check,
        )
    if type(model) is KNeighborsClassifier:
        return knn.predict_exact(model, X, config, method)
    return getattr(model, method)(X)


def fit_estimator(model, X, y, config=None, *, options=None, fit=None):
    """Run a native fit, with the guarded exact GB stage scheduler when eligible.

    ``fit`` may be an orchestration-owned callable (e.g. Pipeline.fit). Its
    output and errors are passed through unchanged; no estimator is replaced.
    """
    options = dict(options or {})
    if fit is None:
        def fit(estimator, features, labels, fit_options):
            return estimator.fit(features, labels, **fit_options)

    if type(model) is GradientBoostingClassifier:
        return gradient_boosting.fit_exact(model, X, y, options, fit, config)
    return fit(model, X, y, options)


def fit_pipeline(pipeline, X, y, config=None):
    """Keep Pipeline.fit's preprocessing, routing and fitted state unchanged."""
    model = pipeline.steps[-1][1]
    if type(model) is not GradientBoostingClassifier:
        return pipeline.fit(X, y)

    def fit(estimator, features, labels, options):
        return pipeline.fit(features, labels, **{
            f"{pipeline.steps[-1][0]}__{key}": value
            for key, value in options.items()
        })

    return fit_estimator(model, X, y, config, fit=fit)
