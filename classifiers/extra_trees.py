"""Shared Extra Trees estimator construction."""

from typing import Any

from sklearn.ensemble import ExtraTreesClassifier


def create(**params: Any) -> ExtraTreesClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return ExtraTreesClassifier(**params)
