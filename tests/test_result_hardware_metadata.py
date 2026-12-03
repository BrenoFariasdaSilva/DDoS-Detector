"""Regression coverage for reproducible hardware provenance in result tables."""

import pandas as pd
import pytest

from utils import run_metadata


SPECS = {"cpu_model": "Test CPU", "cores": 6, "ram_gb": 16.0, "os": "Test OS"}
LABEL = "Test CPU | Cores: 6 | RAM: 16.0 GB | OS: Test OS"


def test_canonical_format_and_position():
    frame = pd.DataFrame({"metric": [0.123456789], "elapsed_time_s": [7],
                          "label": ["attack"]}, index=[12])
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
        frame, column=column, specifications_provider=forbidden_probe,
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
