"""Shared XGBoost estimator construction."""

from typing import Any

from xgboost import XGBClassifier


def create(**params: Any) -> XGBClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return XGBClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> XGBClassifier:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    random_state = config.get("evaluation", {}).get("random_state", 42)
    xgb_params = config.get("models", {}).get("xgboost", {})
    return create(
        eval_metric=xgb_params.get('eval_metric', 'mlogloss'),
        random_state=xgb_params.get('random_state', random_state),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[XGBClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(eval_metric='mlogloss', random_state=42, n_jobs=n_jobs),
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, 10],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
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
        eval_metric="mlogloss", random_state=automl_random_state, n_jobs=n_jobs, **clean_params
    )  # Create XGB instance
