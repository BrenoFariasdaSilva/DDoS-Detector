"""Shared Logistic Regression estimator construction."""

from typing import Any

from sklearn.linear_model import LogisticRegression


def create(**params: Any) -> LogisticRegression:
    """Construct the original estimator with caller-supplied parameters."""
    return LogisticRegression(**params)


def from_stacking_config(config: dict[str, Any]) -> LogisticRegression:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    random_state = config.get("evaluation", {}).get("random_state", 42)
    lr_params = config.get("models", {}).get("logistic_regression", {})
    return create(
        max_iter=lr_params.get('max_iter', 1000),
        random_state=lr_params.get('random_state', random_state),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[LogisticRegression, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(max_iter=5000, random_state=42, n_jobs=n_jobs),
        {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2', 'elasticnet', None],
            'solver': ['lbfgs', 'saga'],
            'l1_ratio': [0.0, 0.5, 1.0],
        },
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(
        random_state=automl_random_state, n_jobs=n_jobs, **clean_params
    )  # Create LR instance with parallel jobs
