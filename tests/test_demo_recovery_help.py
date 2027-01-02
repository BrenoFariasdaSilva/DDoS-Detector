"""Check CPU and recovery demo inspection in an allowlisted checkout without YAML or workers."""

import ast
import io
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from Scripts import demo_container, help_demo, help_demo_recovery
from Scripts.help_arguments import render_arguments
from Scripts.help_probe import state


@pytest.fixture
def minimal_demo(tmp_path: Path, script: str) -> Path:
    """Supply only the selected launcher and parser inputs from the in-memory container context."""
    root = tmp_path / "demo checkout"
    root.mkdir()
    data = demo_container.context(demo_container.ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for path in (script + ".py", "utils/__init__.py", "utils/provenance_options.py"):
            member = archive.getmember(path)
            assert member.isfile()
            stream = archive.extractfile(member)
            assert stream
            dest = root / path
            dest.parent.mkdir(exist_ok=True)
            with stream, dest.open("xb") as output:
                output.write(stream.read())
    return root


@pytest.mark.parametrize("script", ["demo", "demo_recovery"])
@pytest.mark.parametrize("module", [True, False])
def test_recovery_inspection(minimal_demo: Path, script: str, module: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect the same declarations from CLI or ARGS, leaving the isolated checkout untouched."""
    launch = ["-B", "-m", script] if module else [script + ".py"]
    monkeypatch.setenv("COLUMNS", "80")
    native = help_demo.options() if script == "demo" else help_demo_recovery.options()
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
        assert "absent profile" not in result.stdout
        assert ("reviewer package" if script == "demo" else "verified.json") in result.stdout
        keys = ("profile", "fresh") if script == "demo" else ("worker_seconds", "first_profile")
        for key in (*keys, "output"):
            assert script + "." + key in result.stdout
        assert state(minimal_demo) == before


@pytest.mark.parametrize("flag", ["--resume", "--worker-seconds"])
def test_missing_recovery_note(flag: str) -> None:
    """Reject an omitted replay or worker deadline description even with every native option still present."""
    args = help_demo.options() if flag == "--resume" else help_demo_recovery.options()
    notes = tuple(note for note in args.notes if note.key != (flag,))
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(args.parser, args.snapshot, notes)


def test_profile_order() -> None:
    """Require offline choices to match the real profile declaration without importing scientific libraries."""
    source = demo_container.ROOT / "utils" / "demo_control.py"
    (profiles,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf8")).body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PROFILES" for t in node.targets)
    ]
    (profile,) = [a for a in help_demo.options().parser._actions if "--demo-profile" in a.option_strings]
    assert profile.choices == tuple(profiles)
