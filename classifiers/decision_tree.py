"""Shared Decision Tree estimator construction."""

from typing import Any

from sklearn.tree import DecisionTreeClassifier


def create(**params: Any) -> DecisionTreeClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return DecisionTreeClassifier(**params)
