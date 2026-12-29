"""Regression tests for shared logging behavior."""

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.runtime_logging import emit_verbose, redirect_streams


@pytest.mark.parametrize(
    "verbose, yes, no, truthy, expected",
    [
        (True, "yes", "no", False, ["yes"]),
        (False, "yes", "no", False, ["no"]),
        (True, "", "no", False, ["no"]),
        (True, "", "no", True, []),
        (True, None, "no", False, [None]),
        (True, None, "no", True, []),
        (False, "yes", 0, False, [0]),
        (False, "yes", 0, True, []),
    ],
)
def test_verbose(verbose, yes, no, truthy, expected):
    seen: list[Any] = []
    emit_verbose(verbose, yes, no, seen.append, truthy_messages=truthy)
    assert seen == expected


def test_redirect_streams():
    logger = Mock()
    streams = SimpleNamespace(stdout=object(), stderr=object())
    redirect_streams(logger, streams)
    assert streams.stdout is logger and streams.stderr is logger


def test_run_and_import_owned_log_files_close_at_interpreter_shutdown(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = """
import atexit
from pathlib import Path
atexit.register(print, "early exit callback")
import main
assert not Path("Logs/main.log").exists()
main.DATASETS = {}
main.RUN_FUNCTIONS["Play Sound"] = False
main.setup_telegram_bot = lambda: None
main.send_telegram_message = main.send_exception_via_telegram = lambda *args: None
main.main(extract_features=False)
import dataset_converter
"""
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ResourceWarning" not in result.stdout
    assert result.stderr == ""
    assert {path.name for path in (tmp_path / "Logs").glob("*.log")} == {"main.log", "dataset_converter.log"}
    assert "early exit callback" in result.stdout
    assert "early exit callback" in (tmp_path / "Logs" / "dataset_converter.log").read_text(encoding="utf-8")
    assert "Program finished." in (tmp_path / "Logs" / "main.log").read_text(encoding="utf-8")
