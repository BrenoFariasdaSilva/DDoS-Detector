"""Shared FT-Transformer estimator construction."""

from typing import Any

from ft_transformer import FTTransformerClassifier


def create(**params: Any) -> FTTransformerClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return FTTransformerClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> FTTransformerClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    ft_params = config.get("models", {}).get("ft_transformer", {})
    return create(
        epochs=ft_params.get('epochs', 20),
        batch_size=ft_params.get('batch_size', 1024),
        token_dim=ft_params.get('token_dim', 32),
        n_blocks=ft_params.get('n_blocks', 2),
        n_heads=ft_params.get('n_heads', 4),
        dropout=ft_params.get('dropout', 0.1),
        ffn_multiplier=ft_params.get('ffn_multiplier', 2.0),
        learning_rate=ft_params.get('learning_rate', 0.001),
        weight_decay=ft_params.get('weight_decay', 1e-05),
        patience=ft_params.get('patience', 3),
        validation_fraction=ft_params.get('validation_fraction', 0.1),
        min_delta=ft_params.get('min_delta', 0.0001),
        activation=ft_params.get('activation', 'gelu'),
        device=ft_params.get('device', 'auto'),
        prediction_batch_size=ft_params.get('prediction_batch_size', 4096),
        torch_threads=ft_params.get('torch_threads', 1),
        random_state=ft_params.get('random_state', random_state),
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    ft_defaults = dict(config.get("models", {}).get("ft_transformer", {}))  # Copy configured FT-Transformer defaults
    ft_defaults.pop("search_space", None)  # Remove search metadata before estimator construction
    ft_defaults.update(clean_params)  # Apply bounded trial parameters over configured defaults
    ft_defaults["random_state"] = automl_random_state  # Use the active deterministic AutoML seed
    return create(**ft_defaults)  # Create sklearn-compatible FT-Transformer instance
