"""Ordered shared classifier catalog; lazy imports keep classical HPO lightweight."""

from importlib import import_module
from typing import Any

MODULES = {
    'Random Forest': 'random_forest',
    'SVM': 'svm',
    'XGBoost': 'xgboost',
    'Logistic Regression': 'logistic_regression',
    'KNN': 'knn',
    'Nearest Centroid': 'nearest_centroid',
    'Gradient Boosting': 'gradient_boosting',
    'LightGBM': 'lightgbm',
    'MLP (Neural Net)': 'mlp',
    'FT-Transformer': 'ft_transformer',
    'Tabular ResNet': 'tabular_resnet',
    'ResNet18': 'resnet18',
    'AutoEncoder': 'autoencoder',
    'LSTM': 'lstm',
    'Extra Trees': 'extra_trees',
    'Decision Tree': 'decision_tree',
}
OPTIONAL_STACKING_NAMES = ("Extra Trees", "Decision Tree")
STACKING_NAMES = tuple(name for name in MODULES if name not in OPTIONAL_STACKING_NAMES)
AUTOML_NAMES = (
    'Random Forest',
    'XGBoost',
    'LightGBM',
    'Logistic Regression',
    'SVM',
    'Extra Trees',
    'Gradient Boosting',
    'MLP (Neural Net)',
    'Decision Tree',
    'KNN',
    'FT-Transformer',
    'Tabular ResNet',
    'ResNet18',
    'AutoEncoder',
    'LSTM',
)


def module_for(name: str):
    """Return the shared implementation module for a known classifier."""
    if name not in MODULES:
        raise ValueError(f"Unknown classifier name: {name}")
    return import_module(f"classifiers.{MODULES[name]}")


def stacking_prototypes(config: dict[str, Any]) -> dict[str, Any]:
    """Preserve the original ordered stacking prototype registry."""
    result = {name: module_for(name).from_stacking_config(config) for name in STACKING_NAMES}
    enabled = config.get("stacking", {}).get("enabled_classifiers") or ()
    for name in OPTIONAL_STACKING_NAMES:
        if name in enabled:
            result[name] = module_for(name).from_stacking_config(config)
    return result


def enabled_stacking_prototypes(config: dict[str, Any]) -> dict[str, Any]:
    """Apply the existing enabled-classifier policy without notification side effects."""
    models = stacking_prototypes(config)
    names = config.get("stacking", {}).get("enabled_classifiers")
    if names is None:
        return {
            name: model
            for name, model in models.items()
            if name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
        }
    enabled = set(names)
    return {name: model for name, model in models.items() if name in enabled}


def create_automl(name, params, config, random_state, n_jobs):
    """Delegate AutoML's established per-classifier parameter policy."""
    if name not in AUTOML_NAMES:
        raise ValueError(f"Unknown AutoML model name: {name}")
    return module_for(name).from_automl_params(params, config, random_state, n_jobs)
