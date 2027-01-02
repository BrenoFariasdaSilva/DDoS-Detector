"""Check demo recovery inspection in an allowlisted checkout without YAML or workers."""

import io
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from Scripts import demo_container, help_demo_recovery
from Scripts.help_arguments import render_arguments
from Scripts.help_probe import state


@pytest.fixture
def minimal_demo(tmp_path: Path) -> Path:
    """Supply only the recovery launcher and parser inputs from the in-memory container context."""
    root = tmp_path / "demo checkout"
    root.mkdir()
    data = demo_container.context(demo_container.ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for path in ("demo_recovery.py", "utils/__init__.py", "utils/provenance_options.py"):
            member = archive.getmember(path)
            assert member.isfile()
            stream = archive.extractfile(member)
            assert stream
            dest = root / path
            dest.parent.mkdir(exist_ok=True)
            with stream, dest.open("xb") as output:
                output.write(stream.read())
    return root


@pytest.mark.parametrize("module", [True, False])
def test_recovery_inspection(minimal_demo: Path, module: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect the same declarations from CLI or ARGS, leaving the isolated checkout untouched."""
    launch = ["-B", "-m", "demo_recovery"] if module else ["demo_recovery.py"]
    monkeypatch.setenv("COLUMNS", "80")
    native = help_demo_recovery.options()
    before = state(minimal_demo)
    for words, extra in [(["--help"], ""), (["-h"], ""), (["--config", "absent profile"], "--help"), ([], "-h")]:
        result = subprocess.run(
            [sys.executable, "-S", "-W", "error", *launch, *words],
            cwd=minimal_demo,
            env={"HOME": str(minimal_demo), "PATH": "", "COLUMNS": "80", "ARGS": extra, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert result.stdout == native.parser.format_help()
        assert "absent profile" not in result.stdout and "verified.json" in result.stdout
        for key in ("worker_seconds", "first_profile", "output"):
            assert "demo_recovery." + key in result.stdout
        assert state(minimal_demo) == before


def test_missing_recovery_note() -> None:
    """Reject an absent worker deadline description even with every native option still present."""
    args = help_demo_recovery.options()
    notes = tuple(note for note in args.notes if note.key != ("--worker-seconds",))
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(args.parser, args.snapshot, notes)
