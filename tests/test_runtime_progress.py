"""Regression coverage for detached output and exact progress counts."""

import io
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from Logger import Logger, SAO_PAULO_TIMEZONE_NAME
from utils.runtime_progress import DurableTqdm, format_count_progress


def test_iterable_preserves_items_and_final_count():
    stream = io.StringIO()
    assert list(DurableTqdm(range(4), file=stream, leave=False)) == list(range(4))
    text = stream.getvalue()
    assert "0/4" in text and "4/4" in text
    assert "\r" not in text and "[PROGRESS]" in text


def test_forced_refresh_is_bounded_and_close_keeps_partial_count():
    stream = io.StringIO()
    with patch("utils.runtime_progress.time.monotonic", return_value=1):
        with DurableTqdm(total=100, file=stream, leave=False) as bar:
            for index in range(5):
                bar.update()
                bar.set_description(f"stage {index}")
                bar.refresh()
    records = stream.getvalue().splitlines()
    assert len(records) == 2
    assert "5/100" in records[-1] and "100%" not in records[-1]


def test_explicit_disable_is_silent():
    stream = io.StringIO()
    assert list(DurableTqdm([1, 2], file=stream, disable=True)) == [1, 2]
    assert not stream.getvalue()


def test_logger_has_timestamp_and_no_terminal_controls(tmp_path):
    path = tmp_path / "run.log"

    def clock(zone):
        return datetime(2026, 12, 3, 13, 0, tzinfo=timezone.utc).astimezone(zone)

    logger = Logger(str(path), timestamp_timezone=SAO_PAULO_TIMEZONE_NAME, timestamp_now=clock)
    try:
        list(DurableTqdm(range(2), file=logger, desc="\x1b[92mTest\x1b[0m"))
    finally:
        logger.close()
    text = path.read_text()
    assert "\r" not in path.read_bytes().decode() and "\x1b" not in text
    assert "2/2" in text
    assert all(line.startswith("03/12/2026 - 10h00m00s: ") for line in text.splitlines() if line)


def test_supervised_logger_preserves_existing_diagnostics(tmp_path):
    path = tmp_path / "run.log"
    path.write_text("supervisor started\n", encoding="utf-8")
    with patch.dict(os.environ, {"DDOS_DETECTOR_OOM_SUPERVISED": "1"}):
        logger = Logger(str(path), clean=True)
        logger.write("child started\n")
        logger.close()
    assert path.read_text(encoding="utf-8") == "supervisor started\nchild started\n"


def test_recovery_eta_excludes_cached_trials():
    assert "ETA: unavailable" in format_count_progress(8, 10, elapsed=0, recovered=8)
    assert "ETA: 20s" in format_count_progress(9, 10, elapsed=20, recovered=8)
    assert "100.0%" in format_count_progress(10, 10, elapsed=40, recovered=8)


def test_nested_bars_and_tqdm_write_do_not_rewrite_records():
    stream = io.StringIO()
    with DurableTqdm(total=2, file=stream, desc="outer") as outer:
        with DurableTqdm(total=1, file=stream, desc="inner", leave=False) as inner:
            inner.update()
            DurableTqdm.write("message", file=stream)
        outer.update(2)
    text = stream.getvalue()
    assert "\r" not in text and "\x1b" not in text
    assert "inner" in text and "1/1" in text and "2/2" in text
    assert "message\n" in text


def test_progress_record_without_logger_is_timestamped():
    import re

    from utils.runtime_progress import emit_progress_record

    stream = io.StringIO()
    emit_progress_record("\x1b[92m[PCA][CV] Fold 1/10\x1b[0m", stream)
    assert re.fullmatch(
        r"\d{2}/\d{2}/\d{4} - \d{2}h\d{2}m\d{2}s: \[PCA\]\[CV\] Fold 1/10\n",
        stream.getvalue(),
    )
    original = stream.getvalue()
    stream = io.StringIO()
    emit_progress_record(original, stream)
    assert stream.getvalue() == original


def test_failed_iteration_does_not_report_full_completion():
    import pytest

    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="fixture"):
        with DurableTqdm(range(4), file=stream, leave=False) as bar:
            for item in bar:
                if item == 2:
                    raise RuntimeError("fixture")
    assert "2/4" in stream.getvalue() and "4/4" not in stream.getvalue()


@pytest.mark.skipif(os.name != "posix" or not shutil.which("make"), reason="POSIX Make launcher")
def test_detached_log_redirection_is_append_only(tmp_path):
    """Check the actual file description before and after external truncation."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "detached.log"
    path.write_bytes(b"old log content\n")
    (tmp_path / "main.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "log = Path('detached.log')\n"
        "assert sys.stdin.read() == ''\n"
        "print('appended', flush=True)\n"
        "assert log.read_bytes() == b'old log content\\nappended\\n'\n"
        "log.write_bytes(b'')\n"
        "print('new record', file=sys.stderr, flush=True)\n"
    )
    subprocess.run(
        [
            "make",
            "-s",
            "-f",
            str(root / "Makefile"),
            "-o",
            "experiment-dependencies",
            "main",
            "PREPARE_EXPERIMENT=",
            "CLEAR_CMD=:",
            f"PYTHON={sys.executable}",
            "DETACH=True",
            "LOG_DIR=.",
            "LOG_FILE=detached.log",
        ],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONPATH": str(root)},
        timeout=10,
        check=True,
    )
    assert path.read_bytes() == b"new record\n"
