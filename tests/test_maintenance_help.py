"""Isolate legacy maintenance inspection from all operational code and dependencies."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from Scripts import demo_dashboard_help, help_dashboard_demo, maintenance_help
from Scripts.help_arguments import render_arguments
from Scripts.help_maintenance import options


@pytest.mark.parametrize(
    ("name", "warning"),
    [
        ("comments_standardizer", "../Logs"),
        ("configuration_sections_standardizer", "without redaction"),
        ("function_order_validator", "functions_order_report.json"),
        ("function_size_reporter", "function_size_report-general.json"),
        ("functions_committer", "git push"),
        ("imports_placement", "../Logs/imports_placement.log"),
        ("imports_scanner", "Skip relative imports"),
        ("readme_sections_committer", "git push"),
        ("standalone_comments_cleaner", "19 paths in FILES"),
        ("demo_dashboard_check", "Headless Chromium"),
        ("unused_functions_finder", "unused_functions_report.json"),
    ],
)
@pytest.mark.parametrize("module", [True, False])
def test_maintenance_help(
    tmp_path: Path, name: str, warning: str, module: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require offline help and reject mixed requests without creating even a log or bytecode cache."""
    root = tmp_path / "empty copy"
    scripts = root / "Scripts"
    scripts.mkdir(parents=True)
    dashboard = name == "demo_dashboard_check"
    monkeypatch.setenv("COLUMNS", "80")
    helper = "demo_dashboard_help.py" if dashboard else "maintenance_help.py"
    for file in (helper, name + ".py"):
        shutil.copyfile(Path(maintenance_help.__file__).with_name(file), scripts / file)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    launch = ["-B", "-m", "Scripts." + name] if module else ["Scripts/" + name + ".py"]
    requests = [["--help"], ["-h"], ["--help", "extra"], ["--help=bad"], ["--hel"]]
    if dashboard:
        requests.extend([["-hh"], ["--help", "-h"], ["-h=yes"]])
    for args in requests:
        result = subprocess.run(
            [sys.executable, "-S", "-W", "error", *launch, *args],
            cwd=root,
            env={"HOME": str(root), "PATH": str(root), "COLUMNS": "80", "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
        if args in (["--help"], ["-h"]):
            assert result.returncode == 0 and not result.stderr
            if dashboard:
                assert result.stdout == demo_dashboard_help.build_parser().format_help()
                assert "temporary HOME" in result.stdout and "50,001" in result.stdout
            assert warning in " ".join(result.stdout.split()) and "No operational flags" in result.stdout
        else:
            assert result.returncode == 2 and "use -h or --help alone" in result.stderr
    metadata = help_dashboard_demo.options() if dashboard else options(name)
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(metadata.parser, metadata.snapshot, ())


def test_ordinary_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass ordinary legacy tokens unchanged without entering a maintenance program."""
    argv = ["comments_standardizer.py", "--helper", "path/--help", "--name=--help"]
    monkeypatch.setattr(sys, "argv", argv.copy())
    maintenance_help.intercept_help(argv[0])
    assert sys.argv == argv


def test_dashboard_arguments() -> None:
    """Preserve the original ignored tokens without starting any part of the browser exercise."""
    words = ["ordinary", "--helpful", "--host", "--value=--help"]
    demo_dashboard_help.inspect_args(words)
    assert words == ["ordinary", "--helpful", "--host", "--value=--help"]
