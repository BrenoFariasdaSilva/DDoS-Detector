"""Shared AutoEncoder estimator construction."""

from typing import Any

from autoencoder import AutoencoderClassifier


def create(**params: Any) -> AutoencoderClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return AutoencoderClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> AutoencoderClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    autoencoder_params = config.get("models", {}).get("autoencoder", {})
    return create(
        training_strategy=autoencoder_params.get('training_strategy', 'joint'),
        epochs=autoencoder_params.get('epochs', 20),
        batch_size=autoencoder_params.get('batch_size', 1024),
        encoder_hidden_dims=tuple(autoencoder_params.get('encoder_hidden_dims', (128, 64))),
        decoder_hidden_dims=tuple(autoencoder_params.get('decoder_hidden_dims', ())),
        latent_dim=autoencoder_params.get('latent_dim', None),
        latent_ratio=autoencoder_params.get('latent_ratio', 0.25),
        classifier_hidden_dims=tuple(autoencoder_params.get('classifier_hidden_dims', (64,))),
        activation=autoencoder_params.get('activation', 'relu'),
        normalization=autoencoder_params.get('normalization', 'batch_norm'),
        dropout=autoencoder_params.get('dropout', 0.1),
        denoising_noise=autoencoder_params.get('denoising_noise', 0.0),
        reconstruction_loss=autoencoder_params.get('reconstruction_loss', 'mse'),
        reconstruction_loss_weight=autoencoder_params.get('reconstruction_loss_weight', 0.5),
        classification_loss_weight=autoencoder_params.get('classification_loss_weight', 1.0),
        learning_rate=autoencoder_params.get('learning_rate', 0.001),
        weight_decay=autoencoder_params.get('weight_decay', 1e-05),
        patience=autoencoder_params.get('patience', 3),
        validation_fraction=autoencoder_params.get('validation_fraction', 0.1),
        min_delta=autoencoder_params.get('min_delta', 0.0001),
        device=autoencoder_params.get('device', 'auto'),
        allow_device_fallback=autoencoder_params.get('allow_device_fallback', True),
        prediction_batch_size=autoencoder_params.get('prediction_batch_size', 4096),
        data_loader_workers=autoencoder_params.get('data_loader_workers', 0),
        torch_threads=autoencoder_params.get('torch_threads', 1),
        random_state=autoencoder_params.get('random_state', random_state),
    )
