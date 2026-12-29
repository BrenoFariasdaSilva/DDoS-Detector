"""Prepare original splits and optional training-only augmentation.

The calling evaluation remains responsible for releasing any partially created
spill files. The owner is registered before the first disk write.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from classifiers.lstm import LSTM_ROW_ORDER_COLUMN, LSTM_SOURCE_FILE_COLUMN


@dataclass
class FeatureSourceOwner:
    """Matrices and spill files released by the evaluation on every exit path."""

    arrays: dict | None = None


@dataclass
class DatasetTrainingData:
    """Labels, fitted preprocessing, and provenance for feature evaluation."""

    y_train: Any
    y_test: Any
    scaler: Any
    label_encoder: Any
    train_row_metadata: Any
    test_row_metadata: Any
    pca_fit_row_count: int | None
    preprocessing_time_s: float


class DatasetTrainingRuntime(Protocol):
    """Operations used by original splitting and optional synthetic selection."""

    DiskSyntheticSource: Any
    Path: Any
    copy_matrix: Callable[..., Any]
    create_feature_process_temp_directory: Callable[..., Any]
    gc: Any
    is_lstm_classifier_name: Callable[..., Any]
    merge_scaled_training: Callable[..., Any]
    np: Any
    pd: Any
    prepare_evaluation_data_splits: Callable[..., Any]
    select_disk_synthetic_training_rows: Callable[..., Any]
    select_synthetic_training_samples: Callable[..., Any]
    time: Any


def prepare_dataset_training_data(
    file,
    original_input: list,
    prepared_original_splits,
    df_augmented_for_training,
    individual_models: dict,
    stacking_enabled: bool,
    experiment_mode: str,
    augmentation_ratio: float | None,
    execution_mode_str: str,
    pca_input_feature_names: list[str],
    pca_cache_context: dict,
    config: dict,
    owner: FeatureSourceOwner,
    *,
    _runtime: DatasetTrainingRuntime,
) -> DatasetTrainingData | None:
    """Fit preprocessing on original data and append only selected synthetic training rows."""
    preprocessing_started_at = (
        _runtime.time.perf_counter()
    )  # Start preprocessing timer for split, encoding, and scaling.
    needs_lstm_metadata = any(_runtime.is_lstm_classifier_name(name) for name in individual_models) or stacking_enabled
    if prepared_original_splits is not None:
        data_splits = prepared_original_splits.get(
            lambda frame_holder, metadata: _runtime.prepare_evaluation_data_splits(
                frame_holder.pop(), config=config, include_lstm_metadata=metadata, lstm_source_file=file
            ),
            needs_lstm_metadata,
        )
    else:
        data_splits = _runtime.prepare_evaluation_data_splits(
            original_input.pop(), config=config, include_lstm_metadata=needs_lstm_metadata, lstm_source_file=file
        )
    preprocessing_time_s = (
        _runtime.time.perf_counter() - preprocessing_started_at
    )  # Stop preprocessing timer before feature-selection matrices are materialized.

    if data_splits is None:  # If data preparation failed (single-class target)
        return None

    X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder = data_splits[:6]
    train_row_metadata, test_row_metadata = data_splits[6:] if needs_lstm_metadata else (None, None)
    del data_splits  # Drop duplicate split references before augmenting.
    pca_fit_row_count = None  # Fit PCA on every training row unless synthetic rows are appended below.
    synthetic_metadata = None
    if (
        experiment_mode == "original_training_augmented_training"
    ):  # Add synthetic rows only after original split and preprocessing fit.
        if (
            df_augmented_for_training is None or augmentation_ratio is None
        ):  # Require explicit synthetic source and ratio.
            raise ValueError(
                "Training augmentation requires synthetic data and an augmentation ratio"
            )  # Reject incomplete train-time augmentation setup.
        pca_fit_row_count = int(X_train_scaled.shape[0])  # Fit PCA on original rows only.
        if isinstance(df_augmented_for_training, _runtime.DiskSyntheticSource):
            source = df_augmented_for_training
            if list(source.columns) != pca_input_feature_names:
                raise ValueError("Disk synthetic source feature order differs from original schema")
            chunk_rows = max(
                1,
                int(config.get("stacking", {}).get("memory_management", {}).get("process_memmap_chunk_rows", 100000)),
            )
            if prepared_original_splits is not None:
                keep_positions = needs_lstm_metadata and source.source_codes is not None
                augmented = prepared_original_splits.get_disk_augmented(
                    augmentation_ratio,
                    X_train_scaled,
                    X_test_scaled,
                    source,
                    scaler,
                    lambda y_train=y_train, label_encoder=label_encoder: (
                        _runtime.select_disk_synthetic_training_rows(
                            source,
                            y_train,
                            label_encoder,
                            augmentation_ratio,
                            config,
                        )
                    ),
                    chunk_rows,
                    include_positions=keep_positions,
                )
                X_train_scaled, X_test_scaled, y_synthetic = augmented[:3]
                selected_positions = augmented[3] if keep_positions else None
                del augmented
                owner.arrays = {
                    "X_train_scaled": X_train_scaled,
                    "X_test_scaled": X_test_scaled,
                    "spilled_to_memmap": True,
                }
            else:
                selected_positions, y_synthetic = _runtime.select_disk_synthetic_training_rows(
                    source, y_train, label_encoder, augmentation_ratio, config
                )
                spill_dir = _runtime.create_feature_process_temp_directory(file, config=config)
                owner.arrays = {
                    "X_train_scaled": None,
                    "X_test_scaled": None,
                    "spilled_to_memmap": True,
                    "spill_temp_dir": spill_dir,
                }
                owner.arrays["X_train_scaled"] = _runtime.merge_scaled_training(
                    X_train_scaled,
                    source.matrix,
                    selected_positions,
                    scaler,
                    _runtime.Path(spill_dir) / "train.dat",
                    chunk_rows,
                )
                X_train_scaled = owner.arrays["X_train_scaled"]
                owner.arrays["X_test_scaled"] = _runtime.copy_matrix(
                    X_test_scaled, _runtime.Path(spill_dir) / "test.dat", chunk_rows=chunk_rows
                )
                X_test_scaled = owner.arrays["X_test_scaled"]
            if needs_lstm_metadata and source.source_codes is not None and selected_positions is not None:
                synthetic_metadata = _runtime.pd.DataFrame(
                    {
                        "source_file": [f"synthetic:{code}" for code in source.source_codes[selected_positions]],
                        "row_order": source.row_order[selected_positions],
                    }
                )
            del selected_positions
            del source
        else:
            selected_synthetic = _runtime.select_synthetic_training_samples(
                df_augmented_for_training, y_train, label_encoder, augmentation_ratio, config=config
            )  # Select exact per-class synthetic rows from fixed training counts.
            synthetic_features = selected_synthetic.iloc[:, :-1].select_dtypes(
                include=_runtime.np.number
            )  # Preserve numeric feature preprocessing convention.
            missing_synthetic_features = [
                feature for feature in pca_input_feature_names if feature not in synthetic_features.columns
            ]  # Validate original feature schema before transformation.
            if missing_synthetic_features:  # Reject incompatible synthetic samples before fitting any classifier.
                raise ValueError(
                    f"Synthetic training data is missing original feature columns: {missing_synthetic_features}"
                )  # Preserve strict schema identity.
            X_synthetic_scaled = _runtime.np.asarray(
                scaler.transform(synthetic_features[pca_input_feature_names].to_numpy(copy=False))
            )  # Transform synthetic rows with scaler fitted only on original training data.
            y_synthetic = _runtime.np.asarray(
                label_encoder.transform(selected_synthetic.iloc[:, -1].to_numpy(copy=False)),
                dtype=_runtime.np.int64,
            )  # Encode synthetic labels with original-training encoder.
            X_train_scaled = _runtime.np.concatenate(
                (X_train_scaled, X_synthetic_scaled), axis=0
            )  # Combine original and selected synthetic training features only.
            if needs_lstm_metadata and {LSTM_SOURCE_FILE_COLUMN, LSTM_ROW_ORDER_COLUMN}.issubset(
                selected_synthetic.columns
            ):
                synthetic_metadata = _runtime.pd.DataFrame(
                    {
                        "source_file": "synthetic:" + selected_synthetic[LSTM_SOURCE_FILE_COLUMN].astype(str),
                        "row_order": selected_synthetic[LSTM_ROW_ORDER_COLUMN].to_numpy(copy=False),
                    }
                )
            del selected_synthetic, synthetic_features, X_synthetic_scaled
        from utils.stacking.synthetic_lineage import check_selected

        check_selected(X_train_scaled[:pca_fit_row_count], X_test_scaled, X_train_scaled[pca_fit_row_count:], config)
        y_train = _runtime.np.concatenate((y_train, y_synthetic), axis=0)
        if needs_lstm_metadata:
            if synthetic_metadata is None:
                synthetic_metadata = _runtime.pd.DataFrame(
                    {
                        "source_file": "synthetic_training",
                        "row_order": _runtime.np.arange(len(y_synthetic), dtype=_runtime.np.int64),
                    }
                )
            train_row_metadata = _runtime.pd.concat(
                (train_row_metadata, synthetic_metadata), ignore_index=True
            )  # Preserve row-aligned LSTM metadata.
        pca_cache_context.update(
            {
                "data_source": "Original Combined Files" if execution_mode_str == "combined_files" else "Original",
                "experiment_mode": "original_only",
                "augmentation_ratio": None,
                "augmented_sample_count": 0,
                "augmentation_merged_into_training_after_split": False,
            }
        )  # Identify the PCA fit as the original-only fit because synthetic rows are only projected.
        del y_synthetic, synthetic_metadata  # Release ratio-local synthetic allocations before feature evaluation.
        _runtime.gc.collect()  # Reclaim synthetic selection memory before classifier fitting.
    if owner.arrays is None:
        owner.arrays = {
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "spilled_to_memmap": (
                isinstance(X_train_scaled, _runtime.np.memmap) and isinstance(X_test_scaled, _runtime.np.memmap)
            ),
        }  # Private group mappings may be closed independently.
    return DatasetTrainingData(
        y_train,
        y_test,
        scaler,
        label_encoder,
        train_row_metadata,
        test_row_metadata,
        pca_fit_row_count,
        preprocessing_time_s,
    )
