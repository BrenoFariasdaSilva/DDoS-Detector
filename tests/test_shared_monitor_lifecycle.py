"""Regression tests for logging paths and RAM monitor lifecycle."""

from typing import Any

import math
from unittest.mock import Mock

from utils.resource_reporting import sample_ram, start_ram_monitor, stop_ram_monitor
from utils.runtime_logging import prepare_log_path


def test_log_path(tmp_path):
    path = prepare_log_path(tmp_path / "logs", "stacking_only")
    assert path == tmp_path / "logs" / "stacking_only.log"
    assert path.parent.is_dir()
    assert not path.exists()


def test_wait_and_samples():
    event = Mock()
    event.wait.side_effect = [False, False, True]
    read = Mock(side_effect=[10.0, 20.0])
    samples: list[Any] = []
    sample_ram(event, samples, 0.2, read)
    assert samples == [10.0, 20.0]
    assert event.wait.call_count == 3


def test_lifecycle():
    # The sampler does not run a real sampling loop, avoiding timing races in tests.
    sampler = Mock()
    read = Mock(side_effect=[20.0, 40.0])
    state = start_ram_monitor(0.0, read, sampler)
    assert state["interval_seconds"] == 0.1
    assert state["thread"].daemon
    assert state["thread"].name == "training-ram-monitor"
    state["samples"].append(math.nan)
    result = stop_ram_monitor(state, read, 5.0)
    assert state["stop_event"].is_set()
    assert result == {"latest_percent": 40.0, "average_percent": 30.0, "sample_count": 2, "thread_alive": False}
    sampler.assert_called_once_with(state["stop_event"], state["samples"], 0.1)
    assert stop_ram_monitor(None, lambda: 5.0, 1.0)["sample_count"] == 1
