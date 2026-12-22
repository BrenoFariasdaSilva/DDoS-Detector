"""Regression tests for report counts across chunk boundaries."""

import numpy as np
import pandas as pd
import pytest

import dataset_descriptor as descriptor
from utils import descriptor_statistics as stats


def test_global_counts_and_variation(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            " feature ": [1, 1, 1, 2, 2, 2],
            "constant": [4] * 6,
            "mixed": [0.0, np.nan, np.inf, 2.0, 4.0, 9.0],
            "Label": ["one"] * 3 + ["two"] * 3,
        }
    )
    source = tmp_path / "data.csv"
    calls = []

    def count_augmentation(*args):
        calls.append(args)
        return 100

    monkeypatch.setattr(descriptor, "get_augmented_sample_count", count_augmentation)
    monkeypatch.setattr(descriptor, "send_telegram_message", lambda *a: None)
    monkeypatch.setattr(descriptor, "report_resources_usage", lambda *a: (0,) * 6)
    original = descriptor.get_dataset_file_info(str(source), df=frame.copy())
    calls.clear()
    schema: dict = {}
    result = stats.stream_statistics((frame.iloc[i : i + 3] for i in (0, 3)), source, True, descriptor, schema=schema)
    assert len(calls) == 1
    assert result == {k: v for k, v in original.items() if not k.startswith("_raw")}
    assert result["Number of Samples"] == "4"
    assert result["Number of Features"] == "3"
    assert schema == dict(
        numeric=["feature", "constant", "mixed"], label="Label", classes=["one", "two"], too_many_classes=False
    )


def test_mixed_schema_and_custom_target():
    first = pd.DataFrame({"mixed": [1, 2], "float": [1, 1], "Outcome": [0, 0]})
    last = pd.DataFrame({"mixed": ["a", "b"], "float": [1.5, 2.5], "Outcome": [0, 0]})
    schema: dict = {}
    report = stats.stream_statistics([first, last], "input.csv", True, descriptor, "OUTCOME", schema)
    assert schema["numeric"] == ["float", "Outcome"]
    assert schema["label"] == "Outcome"
    assert report["Class Distribution"] == "{0: 4 (100%)}"
    assert report["Number of Labels"] == "1"
    assert report["Categorical Features (object/string)"] == "mixed"


def test_high_cardinality_does_not_publish_partial_counts(monkeypatch):
    monkeypatch.setattr(stats, "MAX_CLASSES", 2)
    schema: dict = {}
    frames = (pd.DataFrame({"value": [j], "Label": [f"unique{j}"]}) for j in range(5))
    report = stats.stream_statistics(frames, "data.csv", True, descriptor, schema=schema)
    assert schema["too_many_classes"]
    assert report["Number of Samples"] == "5"
    assert report["Class Distribution"].startswith("Unavailable")
    assert "unique" not in report["Labels List"]


def test_empty_and_changed_schema():
    assert stats.stream_statistics([], "data.csv", True, descriptor) is None
    frames = [pd.DataFrame({"x": [1]}), pd.DataFrame({"z": [2]})]
    with pytest.raises(ValueError, match="Inconsistent"):
        stats.stream_statistics(frames, "data.csv", True, descriptor)
