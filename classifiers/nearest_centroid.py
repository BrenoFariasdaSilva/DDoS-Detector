"""Shared Nearest Centroid estimator construction."""

from typing import Any

from sklearn.neighbors import NearestCentroid


def create(**params: Any) -> NearestCentroid:
    """Construct the original estimator with caller-supplied parameters."""
    return NearestCentroid(**params)


def from_stacking_config(config: dict[str, Any]) -> NearestCentroid:
    """Build the stacking prototype using its established defaults."""
    del config  # This estimator has no stacking-specific settings.
    return create()


def hpo_config() -> tuple[NearestCentroid, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(),
        {
            'metric': ['euclidean', 'manhattan'],
            'shrink_threshold': [None, 0.1, 0.5, 1.0, 2.0],
        },
    )
