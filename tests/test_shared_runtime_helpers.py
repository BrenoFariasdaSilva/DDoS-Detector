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
