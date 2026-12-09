"""Characterize publication boundaries and partial dataset preparation failures."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder, StandardScaler

import stacking
from classifiers.lstm import LSTM_ROW_ORDER_COLUMN, LSTM_SOURCE_FILE_COLUMN
from utils.lstm_sequences import LSTMSequenceMetadataError, build_lstm_sequence_windows
from utils.stacking.dataset_training_data import FeatureSourceOwner, prepare_dataset_training_data


@pytest.fixture
def evaluation_setup(tmp_path, monkeypatch):
    """Create an isolated evaluation with a shared grid and no cache lookup."""
    original = pd.DataFrame({"a": np.arange(20, dtype=float), "Label": ["x", "y"] * 10})
    config: dict[str, Any] = {
        "stacking": {"methods": {"feature_selection": False, "stacking": False}},
        "evaluation": {"random_state": 11},
    }
    progress = Mock()
    grid = {
        "evaluation_plan": [],
        "plan_printed": True,
        "total_steps": 9,
        "progress_bar": progress,
        "current_combination": 3,
    }
    monkeypatch.setattr(stacking, "send_exception_via_telegram", Mock())

    def evaluate(**kwargs):
        return stacking.evaluate_on_dataset(
            "combined_files_combined",
            original.copy(),
            ["a"],
            None,
            None,
            None,
            {"Model": object()},
            config=config,
            grid_progress=grid,
            source_files=[str(tmp_path / "fixture.csv")],
            **kwargs,
        )

    return evaluate, grid, progress


def test_feature_iteration_releases_iterator_before_matrix_cleanup(evaluation_setup, monkeypatch):
    """Publish feature results in order and close the lazy owner before its arrays."""
    evaluate, grid, progress = evaluation_setup
    events: list[Any] = []

    def feature_sets(*args, **kwargs):
        try:
            yield "Full Features", np.zeros((16, 1)), np.ones((4, 1)), ["a"], None
        finally:
            events.append("closed")

    def evaluate_feature(*args, **kwargs):
        events.append((args[1], args[24]))
        return {("Full Features", "Model"): {"accuracy": 1.0}}, None, args[24] + 1

    original_cleanup = stacking.cleanup_feature_source_arrays

    def cleanup(arrays, **kwargs):
        if arrays is not None:
            events.append("matrix cleanup")
        original_cleanup(arrays, **kwargs)

    monkeypatch.setattr(stacking, "iterate_feature_sets_sequentially", feature_sets)
    monkeypatch.setattr(stacking, "evaluate_single_feature_set", evaluate_feature)
    monkeypatch.setattr(stacking, "cleanup_feature_source_arrays", cleanup)
    assert evaluate() == {("Full Features", "Model"): {"accuracy": 1.0}}
    assert events == [("Full Features", 3), "closed", "matrix cleanup"]
    assert grid["current_combination"] == 4
    progress.close.assert_not_called()


def test_failed_disk_test_copy_cleans_owned_training_mapping(evaluation_setup, tmp_path, monkeypatch):
    """Remove a training spill after test copying fails, preserving the shared grid."""
    evaluate, grid, _ = evaluation_setup
    input_dir = tmp_path / "synthetic"
    input_dir.mkdir()
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    synthetic_df = pd.DataFrame({"a": [100.0, 200.0], "Label": ["x", "y"]})
    source = stacking.DiskSyntheticSource(synthetic_df, ["a"], input_dir, 1)
    built_train_mapping = Mock()
    actual_close = stacking.close_feature_source_memmap

    def fail_copy(source_matrix, target, **kwargs):
        assert Path(target) == spill_dir / "test.dat"
        assert (spill_dir / "train.dat").is_file()
        raise OSError("test copy failed")

    def record_close(matrix, name):
        if isinstance(matrix, np.memmap):
            built_train_mapping(name)
        actual_close(matrix, name)

    monkeypatch.setattr(stacking, "create_feature_process_temp_directory", lambda *_a, **_kw: spill_dir)
    monkeypatch.setattr(
        stacking,
        "select_disk_synthetic_training_rows",
        lambda *_a, **_kw: (np.array([0, 1]), np.array([0, 1])),
    )
    monkeypatch.setattr(stacking, "copy_matrix", fail_copy)
    monkeypatch.setattr(stacking, "close_feature_source_memmap", record_close)
    try:
        with pytest.raises(OSError, match="test copy failed"):
            evaluate(
                experiment_mode="original_training_augmented_training",
                augmentation_ratio=0.25,
                df_augmented_for_training=source,
            )
        built_train_mapping.assert_called_once_with("X_train_scaled")
        assert not spill_dir.exists()
        assert not source.empty
        assert grid["current_combination"] == 3
    finally:
        source.close()


@pytest.mark.parametrize("disk_backed", [False, True])
def test_synthetic_windows_never_bridge_combined_candidate_sources(tmp_path, monkeypatch, disk_backed):
    original = pd.DataFrame({"a": np.arange(20, dtype=float), "Label": ["x", "y"] * 10})
    synthetic = pd.DataFrame(
        {
            "a": [100.0, 101.0, 200.0, 201.0],
            LSTM_SOURCE_FILE_COLUMN: ["a.csv", "a.csv", "b.csv", "b.csv"],
            LSTM_ROW_ORDER_COLUMN: [9, 2, 7, 4],
            "Label": ["x", "y", "x", "y"],
        }
    )
    pool = tmp_path / "pool"
    pool.mkdir()
    source = stacking.DiskSyntheticSource(synthetic, ["a"], pool, 1) if disk_backed else synthetic
    spill = tmp_path / "spill"
    spill.mkdir()
    config = {"evaluation": {"random_state": 11}}
    owner = FeatureSourceOwner()
    monkeypatch.setattr(stacking, "create_feature_process_temp_directory", lambda *_a, **_kw: spill)
    try:
        result = prepare_dataset_training_data(
            str(tmp_path / "original.csv"),
            [original],
            None,
            source,
            {"LSTM": object()},
            False,
            "original_training_augmented_training",
            0.25,
            "combined_files",
            ["a"],
            {},
            config,
            owner,
            _runtime=stacking,
        )
        assert result is not None and owner.arrays is not None
        metadata = result.train_row_metadata.tail(4)
        assert sorted(metadata.groupby("source_file").size()) == [2, 2]
        assert sorted(metadata.row_order.tolist()) == [2, 4, 7, 9]
        assert set(metadata.source_file).isdisjoint(result.test_row_metadata.source_file)
        with pytest.raises(LSTMSequenceMetadataError, match="no windows"):
            build_lstm_sequence_windows(
                owner.arrays["X_train_scaled"][-4:], result.y_train[-4:], metadata, sequence_length=3
            )
    finally:
        stacking.cleanup_feature_source_arrays(owner.arrays, config=config)
        if isinstance(source, stacking.DiskSyntheticSource):
            source.close()


def test_separate_synthetic_loader_preserves_cleaned_source_row_positions(tmp_path):
    source = tmp_path / "original.csv"
    candidates = tmp_path / "Data_Augmentation" / "Samples" / "original_data_augmented.csv"
    candidates.parent.mkdir(parents=True)
    candidates.write_text("a,b,Label\n1,2,x\n,4,y\n3,5,y\n4,6,x\n", encoding="utf-8")
    original = pd.DataFrame({"a": [1.0, 3.0], "b": [2.0, 5.0], "Label": ["x", "y"]})
    result = stacking.load_and_validate_augmented_data(
        str(source), original, config=stacking.get_default_config(), include_lstm_metadata=True
    )
    assert result is not None and result.columns[-1] == "Label"
    assert result[LSTM_SOURCE_FILE_COLUMN].tolist() == [str(candidates.resolve())] * 3
    assert result[LSTM_ROW_ORDER_COLUMN].tolist() == [0, 2, 3]
    assert result.Label.tolist() == ["x", "y", "x"]


def test_legacy_evaluation_preserves_artifact_labels_and_publication_order(evaluation_setup, monkeypatch):
    """Use the persisted preprocessing and publish durable results before notifications."""
    evaluate, grid, progress = evaluation_setup
    events: list[str] = []
    scaler = StandardScaler().fit(np.array([[0.0], [2.0]]))
    encoder = LabelEncoder().fit(["x", "y"])
    artifact = {
        "model": object(),
        "scaler": scaler,
        "transformer": None,
        "input_feature_names": ["a"],
        "model_feature_names": ["a"],
        "label_encoder": encoder,
        "exported_model_filename": "persisted-model.pkl",
    }
    predictions = np.array([1, 0])
    result: dict[str, Any] = {"accuracy": 1.0}

    def load_artifact(*args, **kwargs):
        events.append("lookup")
        return artifact, None

    def predict(*args, **kwargs):
        assert args[0] is artifact["model"]
        assert kwargs["fit_model"] is False
        np.testing.assert_array_equal(kwargs["class_labels"], ["x", "y"])
        np.testing.assert_array_equal(args[4], [[99.0], [199.0]])
        np.testing.assert_array_equal(args[5], [1, 0])
        events.append("predict")
        return (None,) * 7 + (predictions,)

    def cache(*args, **kwargs):
        assert args[1]["exported_model_filename"] == "persisted-model.pkl"
        events.append("cache")

    def matrices(*args, **kwargs):
        assert args[2] is predictions
        events.append("matrices")

    monkeypatch.setattr(stacking, "build_stacking_model_artifact_context", Mock())
    monkeypatch.setattr(stacking, "load_existing_model_if_available", load_artifact)
    monkeypatch.setattr(stacking, "evaluate_individual_classifier", predict)
    monkeypatch.setattr(stacking, "build_runtime_phase_fields", Mock(return_value={}))
    monkeypatch.setattr(stacking, "build_classifier_result_entry", Mock(return_value=result))
    monkeypatch.setattr(stacking, "persist_cache_result_entry", cache)
    monkeypatch.setattr(stacking, "persist_per_run_confusion_matrix_artifacts_safely", matrices)
    monkeypatch.setattr(stacking, "notify_new_best_result_if_applicable", lambda *args: events.append("notification"))
    assert evaluate(
        experiment_mode="legacy_original_training_augmented_testing",
        augmentation_ratio=0.25,
        df_augmented_for_training=pd.DataFrame({"a": [100.0, 200.0], "Label": ["y", "x"]}),
    ) == {("Full Features", "Model"): result}
    assert events == ["lookup", "predict", "cache", "matrices", "notification"]
    assert grid["current_combination"] == 4
    progress.update.assert_called_once_with(1)
