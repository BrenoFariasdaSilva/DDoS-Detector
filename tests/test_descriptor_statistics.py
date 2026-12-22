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
    assert schema.pop("cleaning") == {
        "input_rows": 6,
        "clean_rows": 4,
        "removed_missing": 1,
        "removed_infinite": 1,
        "missing_by_column": {"mixed": 1},
        "infinite_by_column": {"mixed": 1},
        "all_missing_columns": [],
    }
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


@pytest.mark.parametrize(
    ("headers", "requested", "expected"),
    [
        (["x", " #Label "], "Label", "#Label"),
        (["CLASS", "feature"], "Label", "CLASS"),
        (["Class", "Label"], "Label", "Label"),
        (["Class", "Category"], "Label", None),
        (["target_port", "value"], "Label", None),
        (["label", "LABEL"], "Label", None),
        (["Label", "Label.1"], "Label", None),
        (["Label", " Event Type "], "event type", "Event Type"),
        (["Label", "Event Type"], "unknown", None),
    ],
)
def test_resolve_only_unambiguous_targets(headers, requested, expected):
    assert stats.resolve_label(headers, requested) == expected


def test_no_positional_label_inference():
    frame = pd.DataFrame({"packets": [10, 30], "IP.src": ["source-a", "source-b"]})
    schema: dict = {}
    result = stats.stream_statistics([frame], "packet.csv", True, descriptor, schema=schema)
    record: dict = {}
    assert "dataset_labels" in stats.sampling_diagnostics(schema, record)
    assert record["label_column"] is None
    assert schema["classes"] == []
    assert "source-a" not in result["Class Distribution"]


def test_cleaning_diagnostics_track_steps_across_chunks():
    frame = pd.DataFrame(
        {
            " x[0] ": [np.inf, -np.inf, np.inf, 2],
            "other": [np.nan, 4, np.inf, np.nan],
            "Label": ["one"] * 4,
        }
    )
    for split in [1, 2, 3]:
        schema: dict = {}
        chunks = [frame.iloc[:split].copy(), frame.iloc[split:].copy()]
        stats.stream_statistics(chunks, "empty.csv", True, descriptor, schema=schema)
        record: dict = {}
        reason = stats.sampling_diagnostics(schema, record)
        assert "No usable rows out of 4" in reason
        assert record["population"] == 0
        assert record["cleaning"] == {
            "input_rows": 4,
            "clean_rows": 0,
            "removed_missing": 2,
            "removed_infinite": 2,
            "missing_by_column": {"other": 2},
            "infinite_by_column": {"x[0]": 2, "other": 1},
            "all_missing_columns": [],
        }


def test_entirely_missing_columns_need_full_scan():
    first = pd.DataFrame({" Optional ": [np.nan], "sometimes": [np.nan], "Label": ["ClassA"]})
    last = pd.DataFrame({" Optional ": [np.nan], "sometimes": [1], "Label": ["ClassB"]})
    schema: dict = {}
    stats.stream_statistics([first, last], "monday.csv", True, descriptor, schema=schema)
    cleaning = schema["cleaning"]
    assert cleaning["all_missing_columns"] == ["Optional"]
    assert cleaning["removed_missing"] == 2
    assert cleaning["clean_rows"] == 0
