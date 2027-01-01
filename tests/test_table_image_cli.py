"""Check both table-image CLI forms without installing or starting rendering dependencies."""

from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from Scripts.cli_action_coverage import review_digest, verify_actions
from Scripts.help_arguments import render_arguments
from Scripts.help_table_images import MODULE, SCRIPT, options
from utils import table_images


@pytest.mark.parametrize("entry", [MODULE, SCRIPT])
@pytest.mark.parametrize("flag", ["--help", "-h", "--hel", "--help=bad"])
def test_table_help(tmp_path: Path, entry: str, flag: str) -> None:
    """Require native help or usage errors in a standard-library-only copy with no setup or writes."""
    root = tmp_path / "empty installation"
    package = root / "utils"
    package.mkdir(parents=True)
    for name in ("__init__.py", "table_images.py"):
        shutil.copyfile(Path(table_images.__file__).with_name(name), package / name)

    def state() -> dict[Path, tuple[int, bytes | None]]:
        """Include directory changes and bytecode alongside the exact copied sources."""
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in root.rglob("*")}

    before = state()
    result = subprocess.run(
        [sys.executable, "-S", "-W", "error", *entry.split()[1:], flag],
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
    for phrase in (
        "--render HTML PNG",
        "--timeout-ms",
        "30000",
        "--backend",
        "executable:PATH",
        "No YAML",
        "1500 seconds",
        "sudo -n",
        "PIP_USER=0",
        "native fallback",
        "Examples",
    ):
        assert phrase in text


@pytest.mark.parametrize("entry", [MODULE, SCRIPT])
def test_table_inventory(entry: str) -> None:
    """Reject any missing action or incomplete text for either invocation."""
    args = options(entry)
    text = render_arguments(args.parser, args.snapshot, args.notes)
    pin = review_digest(entry, args.snapshot, text)
    coverage = verify_actions(entry, args, text, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (4, 5, "")
    assert verify_actions(entry, args, text.partition("--backend ")[0], pin).problem
    for index in range(4):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(args.parser, args.snapshot, args.notes[:index] + args.notes[index + 1 :])


def test_table_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep setup independent of renderer settings and forward only the last explicit values to the child."""
    setup = Mock()
    render = Mock()
    monkeypatch.setattr(table_images, "ensure_table_images", setup)
    monkeypatch.setattr(table_images, "_browser_render", render)
    monkeypatch.setattr(sys, "argv", ["table_images.py", "--backend", "unused", "--timeout-ms=10"])
    table_images.main()
    setup.assert_called_once_with()
    render.assert_not_called()
    sys.argv.extend(
        [
            "--render",
            "a",
            "b",
            "--render",
            "my file.html",
            "my file.png",
            "--timeout-ms=0",
            "--backend",
            "channel:chrome",
        ]
    )
    table_images.main()
    render.assert_called_once_with(Path("my file.html"), Path("my file.png"), 0, "channel:chrome")
    setup.assert_called_once_with()
