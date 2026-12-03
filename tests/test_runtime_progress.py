"""Regression coverage for detached output and exact progress counts."""
import io
from datetime import datetime, timezone
from unittest.mock import patch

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


def test_recovery_eta_excludes_cached_trials():
    assert "ETA: unavailable" in format_count_progress(8, 10, elapsed=0, recovered=8)
    assert "ETA: 20s" in format_count_progress(9, 10, elapsed=20, recovered=8)
    assert "100.0%" in format_count_progress(10, 10, elapsed=40, recovered=8)
