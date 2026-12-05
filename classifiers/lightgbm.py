"""Shared LightGBM estimator construction."""

from typing import Any

from lightgbm import LGBMClassifier


def create(**params: Any) -> LGBMClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return LGBMClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> LGBMClassifier:
    """Build the stacking prototype using its established defaults."""
    n_jobs = config.get("evaluation", {}).get("n_jobs", 1)
    random_state = config.get("evaluation", {}).get("random_state", 42)
    lgb_params = config.get("models", {}).get("lightgbm", {})
    return create(
        force_row_wise=lgb_params.get('force_row_wise', True),
        min_gain_to_split=lgb_params.get('min_gain_to_split', 0.01),
        random_state=lgb_params.get('random_state', random_state),
        verbosity=lgb_params.get('verbosity', -1),
        n_jobs=n_jobs,
    )


def hpo_config(n_jobs: int) -> tuple[LGBMClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(force_row_wise=True, random_state=42, verbosity=-1, n_jobs=n_jobs),
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, 10, -1],
            'learning_rate': [0.01, 0.1, 0.3],
            'num_leaves': [15, 31, 63],
            'min_child_samples': [10, 20, 30],
            'subsample': [0.6, 0.8, 1.0],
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
        force_row_wise=True, random_state=automl_random_state, verbosity=-1, n_jobs=n_jobs, **clean_params
    )  # Create LGBM instance
