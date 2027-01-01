"""Verify independent reporting modes, offline help and literal Make argument transport."""

from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from Scripts import documentation_report
from Scripts.cli_action_coverage import review_digest, verify_actions
from Scripts.help_arguments import render_arguments
from Scripts.help_documentation import report_arguments


@pytest.mark.parametrize("module", ["documentation_report", "check_docstrings"])
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_offline_report(tmp_path: Path, module: str, flag: str) -> None:
    """Show native help without inventory tools, configuration files, Git or site packages."""
    package = tmp_path / "Scripts"
    package.mkdir()
    for name in {"documentation_report", module}:
        shutil.copyfile(Path(documentation_report.__file__).with_name(name + ".py"), package / (name + ".py"))
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", "Scripts." + module, "--config", "missing file", flag],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "PYTHONUTF8": "1", "COLUMNS": "80"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0 and not result.stderr
    assert before == {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    help_text = " ".join(result.stdout.split())
    for term in ("--config", "--format", "--no-details", "--limit", "--mappings", "--revision", "--base-mappings"):
        assert term in help_text
    if module == "documentation_report":
        assert "Omit for the full report" in help_text and "Requires --base" in help_text
    else:
        assert "make check-docstrings" in help_text and "origin/main" in help_text


def test_report_arguments() -> None:
    """Reject omitted snapshot options or substitution of Make's implicit comparison mode."""
    report = report_arguments()
    entry = report.parser.prog
    text = render_arguments(report.parser, report.snapshot, report.notes)
    assert "Full snapshot, no comparison" in text and "documentation.base" in text
    pin = review_digest(entry, report.snapshot, text)
    result = verify_actions(entry, report, text, pin)
    assert (result.actions, result.spellings, result.problem) == (9, 11, "")
    assert verify_actions(entry, report, text.replace("--no-details", ""), pin).problem
    for index in range(len(report.notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(report.parser, report.snapshot, report.notes[:index] + report.notes[index + 1 :])


def test_check_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep quoted ARGS intact before argv, reject unmatched quotes and propagate the check result."""
    dispatch = Mock(return_value=1)
    monkeypatch.setattr(documentation_report, "main", dispatch)
    monkeypatch.setattr(sys, "argv", ["check_docstrings.py", "--no-details", "--limit", "0"])
    monkeypatch.setenv("ARGS", '--config "my settings.yaml" --details --limit 5')
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("Scripts.check_docstrings", run_name="__main__")
    assert stop.value.code == 1
    dispatch.assert_called_once_with(
        ["--config", "my settings.yaml", "--details", "--limit", "5", "--no-details", "--limit", "0"], check=True
    )
    monkeypatch.setenv("ARGS", '--config "unfinished')
    with pytest.raises(SystemExit) as invalid:
        runpy.run_module("Scripts.check_docstrings", run_name="__main__")
    assert invalid.value.code == 2 and dispatch.call_count == 1
