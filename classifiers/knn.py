"""Shared KNN estimator construction."""

from typing import Any

from sklearn.neighbors import KNeighborsClassifier


def create(**params: Any) -> KNeighborsClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return KNeighborsClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> KNeighborsClassifier:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    knn_params = config.get("models", {}).get("knn", {})
    return create(
        n_neighbors=knn_params.get('n_neighbors', 5),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[KNeighborsClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(n_jobs=n_jobs),
        {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance'], 'metric': ['euclidean', 'manhattan', 'minkowski'], 'p': [1, 2]},
    )


# The reviewed kernel implementation and compatibility path remain intact.
from utils.stacking.knn_prediction import predict_knn as predict_exact  # noqa: E402
