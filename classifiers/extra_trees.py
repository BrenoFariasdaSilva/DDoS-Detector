"""Shared Extra Trees estimator construction."""

from typing import Any

from sklearn.ensemble import ExtraTreesClassifier


def create(**params: Any) -> ExtraTreesClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return ExtraTreesClassifier(**params)


def from_automl_params(
    clean_params: dict[str, Any], config: dict[str, Any],
    automl_random_state: int, n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(random_state=automl_random_state, n_jobs=n_jobs, **clean_params)  # Create ET instance
