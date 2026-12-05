"""Shared ResNet18 estimator construction."""

from typing import Any

from resnet18 import ResNet18Classifier


def create(**params: Any) -> ResNet18Classifier:
    """Construct the original estimator with caller-supplied parameters."""
    return ResNet18Classifier(**params)


def from_stacking_config(config: dict[str, Any]) -> ResNet18Classifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    resnet18_params = config.get("models", {}).get("resnet18", {})
    return create(
        architecture_variant=resnet18_params.get('architecture_variant', 'resnet18_1d'),
        epochs=resnet18_params.get('epochs', 20),
        batch_size=resnet18_params.get('batch_size', 1024),
        initial_channels=resnet18_params.get('initial_channels', 32),
        stage_widths=tuple(resnet18_params.get('stage_widths', (32, 64, 128, 256))),
        kernel_size=resnet18_params.get('kernel_size', 3),
        normalization=resnet18_params.get('normalization', 'batch_norm'),
        activation=resnet18_params.get('activation', 'relu'),
        dropout=resnet18_params.get('dropout', 0.1),
        learning_rate=resnet18_params.get('learning_rate', 0.001),
        weight_decay=resnet18_params.get('weight_decay', 1e-05),
        optimizer=resnet18_params.get('optimizer', 'adamw'),
        class_weight=resnet18_params.get('class_weight', 'none'),
        patience=resnet18_params.get('patience', 3),
        validation_fraction=resnet18_params.get('validation_fraction', 0.1),
        min_delta=resnet18_params.get('min_delta', 0.0001),
        device=resnet18_params.get('device', 'auto'),
        allow_device_fallback=resnet18_params.get('allow_device_fallback', True),
        prediction_batch_size=resnet18_params.get('prediction_batch_size', 4096),
        data_loader_workers=resnet18_params.get('data_loader_workers', 0),
        mixed_precision=resnet18_params.get('mixed_precision', False),
        gradient_clip_norm=resnet18_params.get('gradient_clip_norm', None),
        torch_threads=resnet18_params.get('torch_threads', 1),
        random_state=resnet18_params.get('random_state', random_state),
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    resnet18_defaults = dict(config.get("models", {}).get("resnet18", {}))  # Copy configured ResNet18 defaults
    resnet18_defaults.pop("search_space", None)  # Remove search metadata before estimator construction
    resnet18_defaults.update(clean_params)  # Apply bounded trial parameters over configured defaults
    resnet18_defaults["stage_widths"] = tuple(
        resnet18_defaults.get("stage_widths", (32, 64, 128, 256))
    )  # Normalize YAML list widths for estimator construction
    resnet18_defaults["random_state"] = automl_random_state  # Use the active deterministic AutoML seed
    return create(**resnet18_defaults)  # Create sklearn-compatible one-dimensional ResNet18 instance
