"""Shared Gradient Boosting estimator construction."""

from typing import Any

from sklearn.ensemble import GradientBoostingClassifier

from classifiers._gradient_prediction import (
    gradient_prediction_rows as gradient_prediction_rows,
    predict_gradient_bounded as predict_gradient_bounded,
)
from classifiers import _gradient_training
from classifiers._gradient_training import fit_gradient_training as fit_exact

__all__ = [
    "create",
    "from_stacking_config",
    "hpo_config",
    "predict_exact",
    "fit_exact",
    "gradient_prediction_rows",
    "predict_gradient_bounded",
]


def create(**params: Any) -> GradientBoostingClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return GradientBoostingClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> GradientBoostingClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    gb_params = config.get("models", {}).get("gradient_boosting", {})
    return create(
        random_state=gb_params.get('random_state', random_state),
    )


def hpo_config() -> tuple[GradientBoostingClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(random_state=42),
        {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.3],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'subsample': [0.6, 0.8, 1.0],
        },
    )


def predict_exact(model, X, config=None, method="predict", *, cancellation_check=None):
    """Apply the existing bounded inference policy, including native fallback."""
    return predict_gradient_bounded(
        model,
        X,
        gradient_prediction_rows(config),
        method,
        cancellation_check=cancellation_check,
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    return create(random_state=automl_random_state, **clean_params)  # Create GB instance


def hpo_stage_capacity(model, X, class_count, config):
    """Conservatively decide whether to prefer one admitted multiclass fit.

    Reuse the existing version, ownership, row-count and RAM checks. The
    stage kernel still independently rechecks actual transformed fold input.
    """
    settings = config.get("stacking", {}).get("gradient_boosting_performance", {})
    prefer = settings.get("prefer_stage_parallelism", True)
    if type(prefer) is not bool:
        raise ValueError("prefer_stage_parallelism must be a boolean")
    setting = _gradient_training.validate_gradient_training_workers(settings.get("training_workers", "auto"))
    cap = 4 if setting == "auto" else setting
    if (
        not prefer
        or cap < 2
        or class_count < 3
        or len(X) * 9 // 10 < 4096
        or not _gradient_training._eligible(model, config)
    ):
        return 1
    return _gradient_training._worker_budget(X, class_count, cap)
