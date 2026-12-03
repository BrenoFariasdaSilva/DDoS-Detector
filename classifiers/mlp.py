"""Shared MLP (Neural Net) estimator construction."""

from typing import Any

from sklearn.neural_network import MLPClassifier


def create(**params: Any) -> MLPClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return MLPClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> MLPClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    mlp_params = config.get("models", {}).get("mlp", {})
    return create(
        hidden_layer_sizes=mlp_params.get('hidden_layer_sizes', (100,)),
        max_iter=mlp_params.get('max_iter', 500),
        random_state=mlp_params.get('random_state', random_state),
    )


def hpo_config() -> tuple[MLPClassifier, dict[str, list[Any]]]:
    """Return the original HPO prototype and ordered parameter grid."""
    return (
        create(max_iter=500, random_state=42),
        {
            'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100)],
            'activation': ['relu', 'tanh', 'logistic'],
            'solver': ['adam', 'sgd'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
        },
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    hidden_0 = clean_params.pop("hidden_layer_sizes_0", 100)  # Extract first hidden layer size
    hidden_1 = clean_params.pop("hidden_layer_sizes_1", 0)  # Extract second hidden layer size
    hidden_layers = (hidden_0,) if hidden_1 == 0 else (hidden_0, hidden_1)  # Build hidden layer tuple
    return create(
        hidden_layer_sizes=hidden_layers, random_state=automl_random_state, **clean_params
    )  # Create MLP instance
