"""Shared Decision Tree estimator construction."""

from typing import Any

from sklearn.tree import DecisionTreeClassifier


def create(**params: Any) -> DecisionTreeClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return DecisionTreeClassifier(**params)


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(random_state=automl_random_state, **clean_params)  # Create DT instance


def from_stacking_config(config: dict[str, Any]) -> DecisionTreeClassifier:
    """Build an explicitly enabled tree-family stacking prototype."""
    return create(
        random_state=config.get("models", {})
        .get("decision_tree", {})
        .get("random_state", config.get("evaluation", {}).get("random_state", 42)),
    )
