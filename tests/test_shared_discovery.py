"""Regression tests for naming, deterministic scanning and env checks."""

from typing import Any

from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.dataset_paths import verify_env_file
from utils.feature_names import sanitize_feature_names
from utils.file_discovery import discover_files


@pytest.mark.parametrize(
    "columns, expected",
    [
        (["a:b", "[b]", "x__y", "__", 4, None], ["a_b", "b", "x_y", "", "4", "None"]),
        (["a:b", "a,b"], ["a_b", "a_b"]),
        ("a:b", ["a", "", "b"]),
    ],
)
def test_names(columns, expected):
    assert sanitize_feature_names(columns) == expected
    assert sanitize_feature_names("a:b", scalar_string=True) == ["a_b"]


def test_discover(tmp_path):
    for name in ("b.CSV", "a.csv", "z.txt", "ignored.csv"):
        (tmp_path / name).touch()
    (tmp_path / "directory.csv").mkdir()
    ignored: list[Any]
    skipped: list[Any]
    ignored, skipped = [], []
    result = discover_files(
        str(tmp_path), ".csv", {"b.CSV"}, lambda name, path: name == "ignored.csv", ignored.append, skipped.append
    )
    assert result == [str(tmp_path / "b.CSV")]
    assert ignored == ["ignored.csv"] and skipped == ["a.csv"]
    assert discover_files(str(tmp_path), ".CSV", None, lambda *args: False, ignored.append, skipped.append) == []
    assert discover_files(str(tmp_path), ".csv", None, lambda *args: False, ignored.append, skipped.append) == [
        str(tmp_path / name) for name in ("a.csv", "b.CSV", "ignored.csv")
    ]


def test_env(tmp_path):
    colors = SimpleNamespace(CYAN="", YELLOW="")
    style = SimpleNamespace(RESET_ALL="")
    messages: list[Any] = []
    assert not verify_env_file(str(tmp_path / "script.py"), Path, messages.append, colors, style)
    assert len(messages) == 1 and str(tmp_path / ".env") in messages[0]
    (tmp_path / ".env").mkdir()  # Original checks existence, not file type.
    assert verify_env_file(str(tmp_path / "script.py"), Path, messages.append, colors, style)
    assert len(messages) == 1
