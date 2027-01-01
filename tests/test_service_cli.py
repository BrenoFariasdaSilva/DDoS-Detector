"""Check both service CLI forms without installing or starting services."""

from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from Scripts.cli_action_coverage import review_digest, verify_actions
from Scripts.help_arguments import render_arguments
from Scripts.help_service import MODULE, SCRIPT, options
from utils import service_setup


@pytest.mark.parametrize("entry", [MODULE, SCRIPT])
@pytest.mark.parametrize("flag", ["--help", "-h", "--hel", "--help=bad"])
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ([], ("telegram.enabled", "boot_recovery", "XDG_CONFIG_HOME")),
        (["prepare-experiment"], ("42", "XDG_STATE_HOME")),
        (["run-telegram"], ("--env-file", "0600", "local", "producer", "relay")),
        (["run-experiment"], ("--config", "telegram.enabled")),
        (["run-experiment", "worker.py"], ("wrapper help", "worker help")),
    ],
)
def test_service_help(tmp_path: Path, entry: str, flag: str, command: list[str], expected: tuple[str, ...]) -> None:
    """Inspect service subcommands without provider dependencies and detect any worker launch."""
    root = tmp_path / "empty installation"
    package = root / "utils"
    package.mkdir(parents=True)
    for name in ("__init__.py", "service_setup.py", "service_cli.py"):
        shutil.copyfile(Path(service_setup.__file__).with_name(name), package / name)

    def state() -> dict[Path, tuple[int, bytes | None]]:
        """Capture sandbox bytes and timestamps to expose transient service or worker writes."""
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in root.rglob("*")}

    (root / "worker.py").write_text(
        '"""Leave a failure marker if help launches the worker."""\nopen(\'ran\', \'w\').close()\n',
        encoding="utf-8",
    )
    before = state()
    result = subprocess.run(
        [sys.executable, "-S", "-W", "error", *entry.split()[1:], *command, flag],
        cwd=root,
        env={"LC_ALL": "C", "PYTHONUTF8": "1", "COLUMNS": "80"},
        capture_output=True,
        encoding="utf-8",
        timeout=10,
    )
    assert state() == before
    if flag == "--help=bad":
        assert result.returncode == 2 and "ignored explicit argument" in result.stderr
        return
    assert result.returncode == 0 and not result.stderr
    text = " ".join(result.stdout.split())
    for phrase in (*expected, "Example"):
        assert phrase in text


@pytest.mark.parametrize("entry", [MODULE, SCRIPT])
def test_service_inventory(entry: str) -> None:
    """Require every service option and fail verification when provider guidance is truncated."""
    args = options(entry)
    text = render_arguments(args.parser, args.snapshot, args.notes)
    pin = review_digest(entry, args.snapshot, text)
    coverage = verify_actions(entry, args, text, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (10, 14, "")
    assert verify_actions(entry, args, text.partition("--env-file ")[0], pin).problem
    for index in range(len(args.notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(args.parser, args.snapshot, args.notes[:index] + args.notes[index + 1 :])


def test_service_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve default and explicit setup, literal worker values and last provider options."""
    setup = Mock(return_value=42)
    worker = Mock(return_value=10)
    monkeypatch.setattr(service_setup, "setup", setup)
    monkeypatch.setattr(service_setup, "run_experiment", worker)
    root = Path(service_setup.__file__).resolve().parents[1]
    for command in ([], ["prepare-experiment"]):
        assert service_setup.main(command) == 42
        setup.assert_called_with(root, experiment=bool(command))
    values = ["worker.py", "--name=--help", "my file", "--", "--help"]
    assert service_setup.main(["run-experiment", *values]) == 10
    worker.assert_called_once_with(values)
    provider = Mock(side_effect=ValueError)
    monkeypatch.setattr(service_setup, "telegram_arguments", provider)
    assert service_setup.main(["run-telegram", "--role", "relay", "--role", "local", "--env-file", "/a b"]) == 2
    provider.assert_called_once_with("local", Path("/a b"))
