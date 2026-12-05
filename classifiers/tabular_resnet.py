"""Shared Tabular ResNet estimator construction."""

from typing import Any

from tabular_resnet import TabularResNetClassifier


def create(**params: Any) -> TabularResNetClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return TabularResNetClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> TabularResNetClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    resnet_params = config.get("models", {}).get("tabular_resnet", {})
    return create(
        epochs=resnet_params.get('epochs', 20),
        batch_size=resnet_params.get('batch_size', 1024),
        hidden_width=resnet_params.get('hidden_width', 128),
        n_blocks=resnet_params.get('n_blocks', 3),
        normalization=resnet_params.get('normalization', 'batch_norm'),
        activation=resnet_params.get('activation', 'relu'),
        dropout=resnet_params.get('dropout', 0.1),
        learning_rate=resnet_params.get('learning_rate', 0.001),
        weight_decay=resnet_params.get('weight_decay', 1e-05),
        patience=resnet_params.get('patience', 3),
        validation_fraction=resnet_params.get('validation_fraction', 0.1),
        min_delta=resnet_params.get('min_delta', 0.0001),
        device=resnet_params.get('device', 'auto'),
        prediction_batch_size=resnet_params.get('prediction_batch_size', 4096),
        data_loader_workers=resnet_params.get('data_loader_workers', 0),
        torch_threads=resnet_params.get('torch_threads', 1),
        random_state=resnet_params.get('random_state', random_state),
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    resnet_defaults = dict(
        config.get("models", {}).get("tabular_resnet", {})
    )  # Copy configured Tabular ResNet defaults
    resnet_defaults.pop("search_space", None)  # Remove search metadata before estimator construction
    resnet_defaults.update(clean_params)  # Apply bounded trial parameters over configured defaults
    resnet_defaults["random_state"] = automl_random_state  # Use the active deterministic AutoML seed
    return create(**resnet_defaults)  # Create sklearn-compatible Tabular ResNet instance
