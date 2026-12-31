"""Keep live restart checks byte-exact even when cross-run recovery permits aliases."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils import boot_context, boot_recovery, oom_artifact, oom_notifications
from utils import oom_supervisor as supervisor
from utils.stacking import process_titles

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Primary supervision requires POSIX")


@pytest.fixture
def isolated_launch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace process, boot, signal and notification boundaries until pytest restores them."""
    for key in (supervisor.SUPERVISED_ENV, supervisor.AUTO_RESTART_ATTEMPT_ENV, boot_recovery.REPLAY_ENV):
        monkeypatch.delenv(key, raising=False)
    for name in (
        "child_handshake",
        "maybe_boot_launch",
        "persist_oom_attempt",
        "child_descriptors",
        "inherited_registry",
    ):
        monkeypatch.setattr(boot_recovery, name, Mock(return_value=None))
    for name in ("prepare_launch_notifications", "build_oom_notification_callback", "prepare_attempt"):
        monkeypatch.setattr(oom_notifications, name, Mock(return_value=None))
    monkeypatch.setattr(oom_notifications, "read_native_progress", Mock(return_value={}))
    monkeypatch.setattr(process_titles, "supervisor_title", Mock(return_value=nullcontext()))
    monkeypatch.setattr(supervisor, "signal", Mock(SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT))
    monkeypatch.setattr(supervisor, "time", Mock())
    monkeypatch.setattr(supervisor, "_terminate_child_group", Mock())
    monkeypatch.setattr(supervisor, "capture_oom_baseline", Mock(return_value={}))
    monkeypatch.setattr(supervisor, "_memory_diagnostics", Mock(return_value={}))
    monkeypatch.setattr(boot_context, "capture_context", Mock(return_value={"fixture": True}))
    processes = Mock()
    monkeypatch.setattr(supervisor, "subprocess", processes)
    return processes.Popen


@pytest.mark.parametrize(
    ("name", "change"),
    [
        (worker, edit)
        for worker in ("genetic_algorithm", "stacking")
        for edit in ("none", "docstring", "code", "comment", "setting")
    ]
    + [("stacking", "capture"), ("stacking", "validation")],
)
def test_retry_requires_identical_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_launch: Mock, name: str, change: str
) -> None:
    """Require exact inputs and valid Stacking context before retrying a simulated OOM."""
    script = tmp_path / f"{name}.py"
    config = tmp_path / "config.yaml"
    script.write_bytes(b'"""Original."""\nweight = 1\n')
    config.write_bytes(b"weight: 1\n")
    argv = [str(script), "--config", str(config)]
    context = {"ok": True, "argv": [sys.executable, *argv], "cwd": str(tmp_path)}
    monkeypatch.setattr(supervisor, "capture_execution_context", Mock(return_value=context))
    monkeypatch.setattr(supervisor, "sys", SimpleNamespace(argv=argv, platform="darwin", stderr=sys.stderr))
    compatibility = Mock(return_value="same")
    monkeypatch.setattr(oom_artifact, "compatible_source_digest", compatibility)
    validate = Mock()
    monkeypatch.setattr(boot_context, "validate_context", validate)
    if change == "capture":
        monkeypatch.setattr(boot_context, "capture_context", Mock(side_effect=OSError("missing context")))
    elif change == "validation":
        validate.side_effect = ValueError("stale context")
    first, second = Mock(pid=101), Mock(pid=102)
    isolated_launch.side_effect = [first, second]
    second.wait.return_value = 0

    def fail_once() -> int:
        """Write a synthetic allocation marker and mutate only the selected temporary input."""
        validate.assert_not_called()
        env = isolated_launch.call_args.kwargs["env"]
        marker = Path(env[supervisor.OOM_MARKER_ENV])
        payload = json.dumps({"oom": True, "pid": first.pid}) if name == "stacking" else "oom"
        marker.write_text(payload, encoding="ascii")
        if change == "docstring":
            script.write_bytes(script.read_bytes().replace(b"Original", b"Updated"))
        elif change == "code":
            script.write_bytes(script.read_bytes().replace(b"1", b"2"))
        elif change == "comment":
            config.write_bytes(config.read_bytes() + b"# documentation\n")
        elif change == "setting":
            config.write_bytes(b"weight: 2\n")
        return supervisor.MEMORY_ERROR_EXIT

    first.wait.side_effect = fail_once
    with pytest.raises(SystemExit) as exit_info:
        supervisor.maybe_supervise(str(script), name)
    compatibility.assert_not_called()
    first.wait.assert_called_once_with()
    if name == "stacking" and change in {"none", "validation"}:
        validate.assert_called_once_with({"fixture": True}, Path(supervisor.__file__).resolve().parents[1])
    else:
        validate.assert_not_called()
    if change == "none":
        assert exit_info.value.code == 0
        assert isolated_launch.call_count == 2
        second.wait.assert_called_once_with()
    else:
        assert exit_info.value.code == (79 if name == "genetic_algorithm" else 78)
        assert isolated_launch.call_count == 1
