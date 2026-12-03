"""Regression coverage for reproducible hardware provenance in result tables."""

import pandas as pd
import pytest

from utils import run_metadata

SPECS = {"cpu_model": "Test CPU", "cores": 6, "ram_gb": 16.0, "os": "Test OS"}
LABEL = "Test CPU | Cores: 6 | RAM: 16.0 GB | OS: Test OS"


def test_canonical_format_and_position():
    frame = pd.DataFrame({"metric": [0.123456789], "elapsed_time_s": [7], "label": ["attack"]}, index=[12])
    result = run_metadata.annotate_hardware(frame, specifications_provider=lambda: SPECS)
    assert list(result) == ["metric", "elapsed_time_s", "Hardware", "label"]
    assert result.loc[12, "Hardware"] == LABEL
    pd.testing.assert_frame_equal(result.drop(columns="Hardware"), frame)


@pytest.mark.parametrize("column", ["hardware", "Hardware", "Report_Hardware"])
def test_existing_values_are_authoritative(column):
    frame = pd.DataFrame({column: ["old host", None], "metric": [1, 2]})

    def forbidden_probe():
        pytest.fail("Historical metadata must not be probed or overwritten")

    result = run_metadata.annotate_hardware(
        frame,
        column=column,
        specifications_provider=forbidden_probe,
    )
    pd.testing.assert_frame_equal(result, frame)


def test_failed_probe_and_empty_table():
    def unavailable():
        raise OSError("Unavailable")

    frame = pd.DataFrame({"value": [1]})
    result = run_metadata.annotate_hardware(frame, specifications_provider=unavailable)
    assert result["Hardware"].isna().all()
    empty = run_metadata.annotate_hardware(frame.iloc[:0], specifications_provider=unavailable)
    assert list(empty) == ["value", "Hardware"]
    assert empty.empty


def test_configured_hardware_aliases_and_order():
    original = ["dataset", "elapsed_time_s", "score"]
    header, field = run_metadata.result_hardware_header(original, "hardware")
    assert header == ["dataset", "elapsed_time_s", "hardware", "score"]
    assert field == "hardware"
    assert original == ["dataset", "elapsed_time_s", "score"]
    assert run_metadata.result_hardware_header(["Hardware", "score"], "hardware") == (
        ["Hardware", "score"],
        "Hardware",
    )
    old = pd.DataFrame({"Hardware": ["host A", None], "metric": [1, 2]})
    aligned = run_metadata.align_hardware_column(old, "hardware")
    pd.testing.assert_frame_equal(aligned, old.rename(columns={"Hardware": "hardware"}))
    with pytest.raises(run_metadata.HardwareSchemaError):
        run_metadata.result_hardware_header(["Hardware", "hardware"])
    with pytest.raises(run_metadata.HardwareSchemaError):
        run_metadata.align_hardware_column(old.assign(hardware="host B"), "hardware")


def test_conversion_records_host_without_changing_data(tmp_path, monkeypatch):
    import json

    from utils import conversion_metadata

    monkeypatch.setattr(conversion_metadata, "current_hardware", lambda: LABEL)
    frame = pd.DataFrame({"predictor": [1, 2], "label": ["a", "b"]})
    path = tmp_path / "converted.csv"
    conversion_metadata.observed_conversion(
        lambda data, target: data.to_csv(target, index=False),
        frame,
        path,
    )
    pd.testing.assert_frame_equal(pd.read_csv(path), frame)
    metadata = json.loads(path.with_name("converted.csv.conversion_meta.json").read_text())
    assert metadata["conversion_events"][0]["Hardware"] == LABEL
