"""Shared LSTM estimator construction."""

from typing import Any, Optional

import pandas as pd

from lstm import LSTMClassifier
from utils.lstm_sequences import LSTMSequenceMetadataError, build_lstm_sequence_windows

LSTM_SOURCE_FILE_COLUMN = "__stacking_lstm_source_file"
LSTM_ROW_ORDER_COLUMN = "__stacking_lstm_row_order"


def create(**params: Any) -> LSTMClassifier:
    """Construct the original estimator with caller-supplied parameters."""
    return LSTMClassifier(**params)


def from_stacking_config(config: dict[str, Any]) -> LSTMClassifier:
    """Build the stacking prototype using its established defaults."""
    random_state = config.get("evaluation", {}).get("random_state", 42)
    lstm_params = config.get("models", {}).get("lstm", {})
    return create(
        sequence_length=lstm_params.get('sequence_length', 8),
        sequence_stride=lstm_params.get('sequence_stride', 1),
        minimum_group_length=lstm_params.get('minimum_group_length', 8),
        chronological_field=lstm_params.get('chronological_field', None),
        group_fields=tuple(lstm_params.get('group_fields', ())),
        label_strategy=lstm_params.get('label_strategy', 'final_timestep'),
        mixed_label_window_policy=lstm_params.get('mixed_label_window_policy', 'keep'),
        incomplete_window_policy=lstm_params.get('incomplete_window_policy', 'drop'),
        trusted_sequence_input=lstm_params.get('trusted_sequence_input', False),
        hidden_size=lstm_params.get('hidden_size', 128),
        num_layers=lstm_params.get('num_layers', 1),
        bidirectional=lstm_params.get('bidirectional', False),
        dropout=lstm_params.get('dropout', 0.1),
        normalization=lstm_params.get('normalization', 'layer_norm'),
        classifier_hidden_dims=tuple(lstm_params.get('classifier_hidden_dims', (64,))),
        activation=lstm_params.get('activation', 'relu'),
        epochs=lstm_params.get('epochs', 20),
        batch_size=lstm_params.get('batch_size', 1024),
        learning_rate=lstm_params.get('learning_rate', 0.001),
        weight_decay=lstm_params.get('weight_decay', 1e-05),
        optimizer=lstm_params.get('optimizer', 'adamw'),
        class_weight=lstm_params.get('class_weight', 'none'),
        patience=lstm_params.get('patience', 3),
        validation_fraction=lstm_params.get('validation_fraction', 0.1),
        min_delta=lstm_params.get('min_delta', 0.0001),
        device=lstm_params.get('device', 'auto'),
        allow_device_fallback=lstm_params.get('allow_device_fallback', True),
        prediction_batch_size=lstm_params.get('prediction_batch_size', 4096),
        data_loader_workers=lstm_params.get('data_loader_workers', 0),
        mixed_precision=lstm_params.get('mixed_precision', False),
        gradient_clip_norm=lstm_params.get('gradient_clip_norm', None),
        torch_threads=lstm_params.get('torch_threads', 1),
        random_state=lstm_params.get('random_state', random_state),
        sequence_source_row_count=lstm_params.get('sequence_source_row_count', None),
        discarded_prefix_rows=lstm_params.get('discarded_prefix_rows', None),
        mixed_label_windows=lstm_params.get('mixed_label_windows', None),
        skipped_groups=lstm_params.get('skipped_groups', None),
    )


def from_automl_params(
    clean_params: dict[str, Any],
    config: dict[str, Any],
    automl_random_state: int,
    n_jobs: int,
):
    """Construct this AutoML trial with the established workflow defaults."""
    lstm_defaults = dict(config.get("models", {}).get("lstm", {}))  # Copy configured LSTM defaults
    lstm_defaults.pop("search_space", None)  # Remove search metadata before estimator construction
    lstm_defaults.update(clean_params)  # Apply bounded trial parameters over configured defaults
    lstm_defaults["group_fields"] = tuple(
        lstm_defaults.get("group_fields", ())
    )  # Normalize YAML list grouping fields for estimator construction
    lstm_defaults["classifier_hidden_dims"] = tuple(
        lstm_defaults.get("classifier_hidden_dims", (64,))
    )  # Normalize YAML list head dimensions for estimator construction
    lstm_defaults["random_state"] = automl_random_state  # Use the active deterministic AutoML seed
    return create(**lstm_defaults)  # Create sklearn-compatible supervised LSTM sequence instance


def extract_lstm_row_metadata(df: pd.DataFrame, source_file: str = "single_file") -> pd.DataFrame:
    """Return source_file and row_order metadata aligned to the supplied cleaned frame."""

    if LSTM_SOURCE_FILE_COLUMN in df.columns and LSTM_ROW_ORDER_COLUMN in df.columns:
        return pd.DataFrame(
            {
                "source_file": df[LSTM_SOURCE_FILE_COLUMN].astype(str).to_numpy(copy=False),
                "row_order": df[LSTM_ROW_ORDER_COLUMN].to_numpy(copy=False),
            },
            index=df.index,
        )
    return pd.DataFrame({"source_file": str(source_file), "row_order": df.index.to_numpy(copy=True)}, index=df.index)


def prepare_lstm_sequence_evaluation_inputs(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    train_metadata: Optional[pd.DataFrame],
    test_metadata: Optional[pd.DataFrame],
) -> tuple[Any, Any, Any, Any, dict]:
    """Build verified LSTM train and test windows and enable the estimator trust flag."""

    if train_metadata is None or test_metadata is None:
        raise LSTMSequenceMetadataError(
            "LSTM combination lacks train/test row metadata required for source-local chronological windows"
        )
    X_train_seq, y_train_seq, train_sequence_metadata = window_partition(model, X_train, y_train, train_metadata)
    X_test_seq, y_test_seq, test_sequence_metadata = window_partition(model, X_test, y_test, test_metadata)
    model.set_params(
        trusted_sequence_input=True,
        chronological_field="row_order",
        group_fields=("source_file",),
        sequence_source_row_count=train_sequence_metadata["sequence_source_row_count"],
        discarded_prefix_rows=train_sequence_metadata["discarded_prefix_rows"],
        mixed_label_windows=train_sequence_metadata["mixed_label_windows"],
        skipped_groups=train_sequence_metadata["skipped_groups"],
    )
    return (
        X_train_seq,
        y_train_seq,
        X_test_seq,
        y_test_seq,
        {"train": train_sequence_metadata, "test": test_sequence_metadata},
    )


def window_partition(model: Any, X: Any, y: Any, metadata: pd.DataFrame):
    """Use the same source-local window policy for each independent partition."""
    params = model.get_params(deep=False) if hasattr(model, "get_params") else {}
    length = int(params.get("sequence_length", 8))
    return build_lstm_sequence_windows(
        X,
        y,
        metadata,
        length,
        int(params.get("sequence_stride", 1)),
        int(params.get("minimum_group_length", length)),
        str(params.get("label_strategy", "final_timestep")),
        str(params.get("mixed_label_window_policy", "keep")),
    )
