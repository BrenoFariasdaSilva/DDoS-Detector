"""Regression tests for shared helpers extracted from pipeline entry points."""

import datetime
import math
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from utils import runtime_timing


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (True, 1.0), (12.5, 12.5), ("12", None),
     (datetime.timedelta(seconds=-2), -2.0),
     (datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc), 0.0)],
)
def test_seconds(value, expected):
    assert runtime_timing.to_seconds(value) == expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [(0, None, "0s"), (59.9, None, "59s"), (60, None, "1m 0s"),
     (3601, None, "1h 0m 1s"), (-90061.9, None, "1d 1h 1m 1s"),
     ("10", "71", "1m 1s"), (20, 5, "15s"), ("bad", None, "0s")],
)
def test_execution_time(start, end, expected):
    assert runtime_timing.calculate_execution_time(start, end) == expected


def test_duration_fallback_and_exception_contract():
    value = Mock()
    value.total_seconds.side_effect = ValueError("not timedelta")
    value.timestamp.return_value = 7.5
    assert runtime_timing.to_seconds(value) == 7.5
    with pytest.raises(ValueError):
        runtime_timing.calculate_execution_time(math.nan)
    with pytest.raises((ValueError, OverflowError)):
        runtime_timing.calculate_execution_time(math.inf)
    convert = Mock(side_effect=[2.0, 5.0])
    assert runtime_timing.calculate_execution_time(1, 3, convert=convert) == "3s"
    assert convert.call_count == 2


def test_eta_uses_explicit_timezone_and_rolls_over_midnight():
    clock = Mock(wraps=datetime)
    clock.datetime.now.return_value = datetime.datetime(
        2026, 12, 2, 23, 59, tzinfo=ZoneInfo("America/Sao_Paulo")
    )
    options = {"datetime_module": clock, "zone_info": ZoneInfo,
               "timezone_name": "America/Sao_Paulo"}
    assert runtime_timing.format_estimated_finish_time_suffix(
        120, **options
    ) == " | Estimated Finish Time: 00h:01m-03/12/2026"
    clock.datetime.now.assert_called_once_with(ZoneInfo("America/Sao_Paulo"))
    for value in (None, -1, math.nan, math.inf, "invalid"):
        assert runtime_timing.format_estimated_finish_time_suffix(value, **options) == ""
def path_callbacks():
    """Build caller-like dependencies without importing ML entry points."""
    from functools import partial
    from types import SimpleNamespace

    from utils import dataset_paths

    output = Mock()
    style = SimpleNamespace(RESET_ALL="")
    colors = SimpleNamespace(GREEN="", CYAN="", RED="", YELLOW="")
    options = {"verbose_output": output, "colors": colors, "style": style}
    entry = partial(dataset_paths.resolve_entry_with_trailing_space, **options)
    full = partial(dataset_paths.resolve_full_trailing_space_path,
                   resolve_entry_with_trailing_space=entry, **options)
    verify = partial(dataset_paths.verify_filepath_exists,
                     resolve_full_trailing_space_path=full, **options)
    return entry, full, verify, output


def test_path_resolution_preserves_caller_root_and_quotes(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    dataset = repo / "data.csv"
    dataset.write_text("feature,label\n1,0\n")
    cwd = tmp_path / "other"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    _, _, verify, _ = path_callbacks()
    options = {"source_file": str(repo / "stacking.py")}
    assert verify("data.csv", **options)
    assert verify(f' "{dataset}" ', **options)
    for value in (None, "", "  ", "missing.csv", dataset):
        assert not verify(value, **options)


def test_path_resolution_preserves_real_rename_and_fallback(tmp_path):
    old = tmp_path / "dataset "
    old.mkdir()
    (old / "data.csv ").touch()
    _, full, verify, _ = path_callbacks()
    expected = tmp_path / "dataset" / "data.csv"
    # Legacy checker returns False when the repaired path equals the candidate.
    assert not verify(str(expected), source_file=__file__)
    assert expected.exists()
    assert verify(str(expected), source_file=__file__)
    assert not old.exists()
    missing = str(tmp_path / "absent" / "data.csv")
    assert full(missing) == missing


def test_path_rename_failure_keeps_original(tmp_path, monkeypatch):
    from utils import dataset_paths

    path = tmp_path / "file "
    path.touch()
    entry, _, _, output = path_callbacks()
    monkeypatch.setattr(dataset_paths.os, "rename", Mock(side_effect=OSError))
    assert entry(str(tmp_path), path.name, "file") == str(path)
    assert path.exists()
    assert "Failed to rename" in output.call_args.kwargs["true_string"]
@pytest.mark.parametrize(
    ("value", "expected"),
    [(1.23459, "1.2345"), (-1.23459, "-1.2345"), ("2.5", "2.5000"),
     (-0.00001, "0.0000"), (None, None), (math.nan, None), (math.inf, None),
     ("bad", None), (True, "1.0000")],
)
def test_truncate_value(value, expected):
    from utils.numeric_formatting import truncate_value

    assert truncate_value(value) == expected
