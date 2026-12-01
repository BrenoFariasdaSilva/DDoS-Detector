"""Shared Decision Tree estimator construction."""

from typing import Any

from sklearn.tree import DecisionTreeClassifier


def create(**params: Any) -> DecisionTreeClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return DecisionTreeClassifier(**params)


def from_automl_params(
    clean_params: dict[str, Any], config: dict[str, Any],
    automl_random_state: int, n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(random_state=automl_random_state, **clean_params)  # Create DT instance
