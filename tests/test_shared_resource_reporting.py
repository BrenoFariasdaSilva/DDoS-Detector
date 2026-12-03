"""Test resource formatting and read-only monitoring boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils import resource_reporting as resource
from utils.run_metadata import get_hardware_specifications


def test_optional_psutil():
    platform = SimpleNamespace(system=lambda: "Darwin", release=lambda: "test")
    subprocess = SimpleNamespace(check_output=Mock(return_value=b"Test CPU\n"))
    assert get_hardware_specifications(None, platform, subprocess, optional_psutil=True) == {
        "cpu_model": "Test CPU",
        "cores": None,
        "ram_gb": None,
        "os": "Darwin test",
    }
    with pytest.raises(AttributeError):
        get_hardware_specifications(None, platform, subprocess)


def test_snapshot(tmp_path):
    path = tmp_path / "memory_samples.jsonl"
    path.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")
    assert resource.read_latest_snapshot(tmp_path) == {"a": 2}
    assert resource.read_latest_snapshot(None) == {}
    path.write_text("", encoding="utf-8")
    assert resource.read_latest_snapshot(tmp_path) == {}


@pytest.mark.parametrize(
    "value, percent, gib",
    [
        (None, "unavailable", "unavailable"),
        ("nan", "unavailable", "unavailable"),
        (float("inf"), "unavailable", "unavailable"),
        (-1, "-1.0%", "unavailable"),
        (0, "0.0%", "0.0 GiB"),
        (2**30, "1073741824.0%", "1.0 GiB"),
    ],
)
def test_format(value, percent, gib):
    assert resource.format_percent(value) == percent
    assert resource.format_gib(value) == gib


def test_suffixes():
    mem = SimpleNamespace(total=4 * 2**30, available=2**30, percent=75.0)
    assert (
        resource.wgangp_suffix(mem, 12.5, 2**30, [(0, 10, 1, 4)], 25)
        == " | System RAM: 3.0/4.0 GiB (75.0%) | Process RAM: 1.00 GiB | CPU: 12.5%"
        " | Process CPU: 25.0% | GPU Usage: GPU 0: 10% | GPU VRAM: GPU 0: 1/4 MiB (25.0%)"
    )
    snapshot = {
        "target_cpu_percent": 25,
        "host_cpu_percent": 12.5,
        "target_rss_bytes": 2**30,
        "total_memory_bytes": 4 * 2**30,
        "available_memory_bytes": 2**30,
        "system_ram_percent": 75,
    }
    result = resource.stacking_suffix(
        snapshot,
        True,
        resolve=resource.first_resource_value,
        percent=resource.format_percent,
        gib=resource.format_gib,
        gib_number=lambda value: resource.format_gib_number(value, resource.format_gib),
    )
    assert (
        result
        == " | Worker CPU: 25.0% | System CPU: 12.5% | Worker RAM: 1.0 GiB"
        " | System RAM: 3.0/4.0 GiB (75.0%) | Worker CPU Unit: one logical CPU | Worker RAM Unit: RSS"
    )
