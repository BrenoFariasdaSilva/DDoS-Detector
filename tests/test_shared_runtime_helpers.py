"""Regression tests for shared helpers extracted from pipeline entry points."""

import datetime
import math
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from utils import runtime_timing


@pytest.mark.parametrize('failure', [None, 'connect', 'getsockname'])
def test_local_ip_lookup_always_closes_socket(monkeypatch, failure):
    import socket
    import telegram_bot

    class ProbeSocket(socket.socket):
        def connect(self, address):
            if failure == 'connect':
                raise OSError('network unavailable')

        def getsockname(self):
            if failure == 'getsockname':
                raise OSError('interface disappeared')
            return ('192.0.2.1', 80)

    connection = ProbeSocket(socket.AF_INET, socket.SOCK_DGRAM)
    monkeypatch.setattr(telegram_bot.socket, 'socket', lambda *args: connection)
    try:
        assert telegram_bot.get_local_ip() == ('127.0.0.1' if failure else '192.0.2.1')
        assert connection.fileno() == -1
    finally:
        connection.close()


def test_local_ip_lookup_preserves_cancellation(monkeypatch):
    import telegram_bot

    monkeypatch.setattr(telegram_bot.socket, 'socket', Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        telegram_bot.get_local_ip()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, 1.0),
        (12.5, 12.5),
        ("12", None),
        (datetime.timedelta(seconds=-2), -2.0),
        (datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc), 0.0),
    ],
)
def test_seconds(value, expected):
    assert runtime_timing.to_seconds(value) == expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0, None, "0s"),
        (59.9, None, "59s"),
        (60, None, "1m 0s"),
        (3601, None, "1h 0m 1s"),
        (-90061.9, None, "1d 1h 1m 1s"),
        ("10", "71", "1m 1s"),
        (20, 5, "15s"),
        ("bad", None, "0s"),
    ],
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
    clock.datetime.now.return_value = datetime.datetime(2026, 12, 2, 23, 59, tzinfo=ZoneInfo("America/Sao_Paulo"))
    options = {"datetime_module": clock, "zone_info": ZoneInfo, "timezone_name": "America/Sao_Paulo"}
    assert (
        runtime_timing.format_estimated_finish_time_suffix(120, **options)
        == " | Estimated Finish Time: 00h:01m-03/12/2026"
    )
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
    full = partial(dataset_paths.resolve_full_trailing_space_path, resolve_entry_with_trailing_space=entry, **options)
    verify = partial(dataset_paths.verify_filepath_exists, resolve_full_trailing_space_path=full, **options)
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
    [
        (1.23459, "1.2345"),
        (-1.23459, "-1.2345"),
        ("2.5", "2.5000"),
        (-0.00001, "0.0000"),
        (None, None),
        (math.nan, None),
        (math.inf, None),
        ("bad", None),
        (True, "1.0000"),
    ],
)
def test_truncate_value(value, expected):
    from utils.numeric_formatting import truncate_value

    assert truncate_value(value) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/repo/Datasets/CICDDoS2019/01-12/file.csv", "CICDDoS2019"),
        ("/Datasets/LATAM DDoS IoT", "LATAM DDoS IoT"),
        ("/Datasets/", ""),
        ("Datasets/test.csv", "test.csv"),
        ("/tmp/folder/", ""),
    ],
)
def test_dataset_name(path, expected):
    from utils.run_metadata import get_dataset_name

    assert get_dataset_name(path) == expected


@pytest.mark.parametrize(
    ("system", "output", "expected"),
    [
        ("Windows", b"Name\nTest CPU\n", "Test CPU"),
        ("Darwin", b"Apple M1\n", "Apple M1"),
        ("Other", b"", "Unknown"),
        ("Windows", b"malformed", "Unknown"),
    ],
)
def test_hardware_metadata(monkeypatch, system, output, expected):
    import psutil

    from utils import run_metadata

    monkeypatch.setattr(run_metadata.platform, "system", lambda: system)
    monkeypatch.setattr(run_metadata.platform, "release", lambda: "test")
    command = Mock(return_value=output)
    monkeypatch.setattr(run_metadata.subprocess, "check_output", command)
    monkeypatch.setattr(psutil, "cpu_count", Mock(return_value=4))
    monkeypatch.setattr(psutil, "virtual_memory", Mock(return_value=Mock(total=8 * 1024**3)))
    assert run_metadata.get_hardware_specifications(psutil) == {
        "cpu_model": expected,
        "cores": 4,
        "ram_gb": 8.0,
        "os": f"{system} test",
    }
    if system == "Darwin":
        command.assert_called_once_with(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif system == "Windows":
        command.assert_called_once_with("wmic cpu get Name", shell=True)
    else:
        command.assert_not_called()


def test_linux_hardware_metadata(monkeypatch):
    from unittest.mock import mock_open
    import psutil

    from utils import run_metadata

    monkeypatch.setattr(run_metadata.platform, "system", lambda: "Linux")
    monkeypatch.setattr(run_metadata, "open", mock_open(read_data="model name : Test CPU\n"), raising=False)
    assert run_metadata.get_hardware_specifications(psutil)["cpu_model"] == "Test CPU"
    monkeypatch.setattr(run_metadata, "open", Mock(side_effect=OSError))
    assert run_metadata.get_hardware_specifications(psutil)["cpu_model"] == "Unknown"


def test_figure_export_resizes_and_closes():
    from utils.figure_export import ensure_figure_min_4k_and_save

    plot = Mock()
    fig = plot.gcf.return_value
    fig.get_size_inches.return_value = (8, 6)
    fig.get_dpi.return_value = 100
    ensure_figure_min_4k_and_save(plot, None, "figure.png", 200, bbox_inches="tight")
    fig.set_size_inches.assert_called_once_with(19.2, 10.8)
    fig.savefig.assert_called_once_with("figure.png", bbox_inches="tight", dpi=200)
    plot.close.assert_called_once_with(fig)
    fig.savefig.side_effect = OSError
    with pytest.raises(OSError):
        ensure_figure_min_4k_and_save(plot, fig, "bad.png")
    assert plot.close.call_count == 2


def test_figure_export_missing_path_and_no_unnecessary_resize():
    from utils.figure_export import ensure_figure_min_4k_and_save

    plot, fig = Mock(), Mock()
    fig.get_size_inches.return_value = (40, 30)
    fig.get_dpi.return_value = 100
    with pytest.raises(ValueError, match="path must be provided"):
        ensure_figure_min_4k_and_save(plot, fig)
    plot.close.assert_not_called()
    ensure_figure_min_4k_and_save(plot, fig, "ok.png")
    fig.set_size_inches.assert_not_called()
    fig.savefig.assert_called_once_with("ok.png")
    plot.close.assert_called_once_with(fig)
