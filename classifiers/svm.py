"""Shared SVM estimator construction."""

from typing import Any

from sklearn.svm import SVC


def create(**params: Any) -> SVC:
    """Construct the original estimator with caller-supplied parameters."""
    return SVC(**params)


def from_stacking_config(config: dict[str, Any]) -> SVC:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    svm_params = config.get("models", {}).get("svm", {})
    return create(
        kernel=svm_params.get('kernel', 'rbf'),
        probability=svm_params.get('probability', True),
        random_state=svm_params.get('random_state', random_state),
    )


def hpo_config(estimator: Any) -> tuple[Any, dict[str, list[Any]]]:
    """Pair the selected SVM backend with the unchanged HPO grid."""
    return estimator, {
        'C': [0.0001, 0.001, 0.1, 1, 10, 100],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    }


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(probability=True, random_state=automl_random_state, **clean_params)  # Create SVM instance
