"""Check the read-only Stacking memory command without observing any host or process."""

from collections import defaultdict
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import psutil
import pytest

from utils.stacking import memory_telemetry as telemetry

_ROOT = Path(__file__).resolve().parents[1]
_TARGET = ["52", "--tgid", "51", "--started", "42.5"]


@pytest.mark.parametrize("module", [True, False])
@pytest.mark.parametrize("flag", ["-h", "--h", "--he", "--hel", "--help", "--help="])
def test_offline_memory_help(tmp_path: Path, module: bool, flag: str) -> None:
    """Exercise both entry paths without site packages and detect new files even on malformed help."""
    from Scripts.help_memory import options, section

    script = "utils/stacking/memory_telemetry.py"
    files = [script, "utils/__init__.py", "utils/stacking/__init__.py", "utils/stacking/memory_cli.py"]
    files.extend(str(path.relative_to(_ROOT)) for path in (_ROOT / "Scripts").glob("*.py"))
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(_ROOT / name, tmp_path / name)
    before = set(tmp_path.rglob("*"))
    command = ["-B", "-S", "-m", "utils.stacking.memory_telemetry"] if module else ["-S", script]
    result = subprocess.run(
        [sys.executable, "-E", *command, flag], cwd=tmp_path, text=True, capture_output=True, timeout=15
    )
    assert set(tmp_path.rglob("*")) == before
    if flag == "--help=":
        assert result.returncode == 2 and not result.stdout
        assert "--help" in result.stderr and "error:" in result.stderr
        return
    assert result.returncode == 0 and not result.stderr
    assert section(options()) in result.stdout
    for word in ("-h", "--help", "id", "--tgid", "--started", "--threshold-percent", "--json"):
        assert word in result.stdout
    assert "No YAML or environment overrides" in result.stdout
    assert 'python -B -m utils.stacking.memory_telemetry "$ID" --tgid "$TGID" --started "$STARTED"' in result.stdout
    for key in ("example", "uid", "gib", "seconds", "bytes", "90", "100", "linux"):
        assert key in result.stdout.lower()


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace process lookup, task reads, sampling and free with recording adapters for a synthetic Linux task."""
    monkeypatch.setattr(telemetry, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(os, "getuid", Mock(return_value=1001), raising=False)
    leader = Mock()
    leader.uids.return_value = SimpleNamespace(real=1001, effective=1001)
    leader.create_time.return_value = 42.5
    process = Mock(return_value=leader)
    read = Mock(return_value="Tgid: 51")
    sample = Mock(return_value={"tgid": 51, "rss_bytes": 1 << 30})
    free = Mock(return_value=SimpleNamespace(stdout=" free output\n"))
    monkeypatch.setattr(psutil, "Process", process)
    monkeypatch.setattr(telemetry, "_read", read)
    monkeypatch.setattr(telemetry, "sample_process", sample)
    monkeypatch.setattr(subprocess, "run", free)
    return SimpleNamespace(process=process, leader=leader, read=read, sample=sample, free=free)


def test_json_identity_checks(probe: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """Require two identity checks, the default threshold, raw byte values and the bounded free invocation."""
    telemetry.main([*_TARGET, "--json"])
    assert probe.read.call_args_list == [call(Path("/proc/52/status"))] * 2
    assert probe.process.call_args_list == [call(51)] * 2
    probe.sample.assert_called_once_with(52, expected_start=42.5, threshold_percent=90.0)
    probe.free.assert_called_once_with(["/usr/bin/free", "-h"], capture_output=True, check=True, text=True, timeout=3)
    assert json.loads(capsys.readouterr().out) == {"tgid": 51, "rss_bytes": 1 << 30, "free_h": "free output"}


@pytest.mark.parametrize("threshold", ["0", "100"])
def test_threshold_endpoints(probe: SimpleNamespace, capsys: pytest.CaptureFixture[str], threshold: str) -> None:
    """Keep the default human-readable report usable at both limits when free is missing."""
    probe.free.side_effect = FileNotFoundError
    probe.sample.return_value = defaultdict(type(None), tgid=51, host_total_bytes=1 << 30, cgroups=[])
    telemetry.main([*_TARGET, "--threshold-percent", threshold])
    probe.sample.assert_called_once_with(52, expected_start=42.5, threshold_percent=float(threshold))
    text = capsys.readouterr().out
    assert "host_total: 1.000 GiB" in text and "free -h unavailable" in text
    assert f"Pressure threshold {threshold}%" in text


@pytest.mark.parametrize(
    "argv",
    [[], ["52"], _TARGET[:-2], ["0", *_TARGET[1:]], [*_TARGET, "--threshold-percent", "101"], [*_TARGET, "--help="]],
)
def test_invalid_memory_arguments(probe: SimpleNamespace, argv: list[str]) -> None:
    """Reject incomplete identity, invalid bounds and malformed help before any task access."""
    with pytest.raises(SystemExit) as rejected:
        telemetry.main(argv)
    assert rejected.value.code == 2
    probe.read.assert_not_called()
    probe.process.assert_not_called()
    probe.sample.assert_not_called()
    probe.free.assert_not_called()


@pytest.mark.parametrize("change", ["owner", "reuse", "task", "sample"])
def test_memory_identity_change(probe: SimpleNamespace, capsys: pytest.CaptureFixture[str], change: str) -> None:
    """Suppress reports and free when the initial owner or the identity across the sample cannot be trusted."""
    if change == "owner":
        probe.leader.uids.return_value.effective = 1002
    elif change == "reuse":
        probe.leader.create_time.side_effect = [42.5, 43.0]
    elif change == "task":
        probe.read.side_effect = ["Tgid: 51", "Tgid: 53"]
    else:
        probe.sample.return_value["tgid"] = None
    with pytest.raises(SystemExit) as rejected:
        telemetry.main([*_TARGET, "--json"])
    assert rejected.value.code == 2 and not capsys.readouterr().out
    assert probe.sample.call_count == (0 if change == "owner" else 1)
    probe.free.assert_not_called()


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_imported_probe_help(probe: SimpleNamespace, flag: str) -> None:
    """Preserve argparse's successful exit before any observations for callers passing argv to main."""
    with pytest.raises(SystemExit) as stopped:
        telemetry.main([flag])
    assert stopped.value.code == 0
    probe.read.assert_not_called()
    probe.process.assert_not_called()
    probe.sample.assert_not_called()
    probe.free.assert_not_called()
