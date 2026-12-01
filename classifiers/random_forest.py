"""Shared Random Forest estimator construction."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier

from utils.stacking.random_forest_prediction import predict_random_forest as predict_exact


__all__ = ["create", "from_stacking_config", "hpo_config", "predict_exact"]


def create(**params: Any) -> RandomForestClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return RandomForestClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> RandomForestClassifier:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    random_state = config.get("evaluation", {}).get("random_state", 42)
    rf_params = config.get("models", {}).get("random_forest", {})
    return create(
        n_estimators=rf_params.get('n_estimators', 100),
        random_state=rf_params.get('random_state', random_state),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[RandomForestClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(random_state=42, n_jobs=n_jobs),
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
        },
    )
