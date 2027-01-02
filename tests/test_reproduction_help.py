"""Exercise the actual reviewer help path without installing workers or providing source data."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from Scripts import help_reproduction, reproduction
from Scripts.help_arguments import render_arguments
from Scripts.help_probe import state


@pytest.mark.parametrize(
    "direct,forwarded",
    [
        (["--help"], ""),
        (["-h"], ""),
        ([reproduction.CREATE, "--help"], ""),
        ([reproduction.VERIFY], "-h"),
        ([reproduction.CREATE, "--config", "absent profile"], "--help"),
        ([], "reproduction-verify --reproduction-extract 'new tree' --help"),
    ],
)
def test_offline(tmp_path: Path, direct: list[str], forwarded: str) -> None:
    """Match the full module response without YAML, archive workers, configuration or writes."""
    for package, modules in (
        (
            "Scripts",
            ("reproduction", "help_reproduction", "help_recovery", "help_arguments", "help_pages", "parser_metadata"),
        ),
        ("utils", ("__init__", "provenance_options")),
    ):
        folder = tmp_path / package
        folder.mkdir()
        for name in modules:
            shutil.copyfile(reproduction.ROOT / package / f"{name}.py", folder / f"{name}.py")
    before = state(tmp_path)
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", "Scripts.reproduction", *direct],
        env={"HOME": str(tmp_path), "ARGS": forwarded, "PATH": "", "COLUMNS": "80"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert state(tmp_path) == before
    parser = reproduction.build_parser(help_reproduction.ENTRY)
    arguments = help_reproduction.options(parser)
    assert result.stdout.endswith(render_arguments(parser, arguments.snapshot, arguments.notes) + "\n")
    assert "No upload" in result.stdout and "absent profile" not in result.stdout
    for key in ("reproduction.archive", "reproduction.extract", "provenance.enabled", "provenance.directory"):
        assert key in result.stdout


def test_missing_note() -> None:
    """Reject an omitted recording control even if the native declaration remains unchanged."""
    parser = reproduction.build_parser(help_reproduction.ENTRY)
    arguments = help_reproduction.options(parser)
    with pytest.raises(ValueError):
        render_arguments(parser, arguments.snapshot, arguments.notes[:-1])
