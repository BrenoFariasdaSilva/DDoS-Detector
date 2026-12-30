"""Check terminal output without starting training or touching experiment data."""

from io import StringIO
import json
from pathlib import Path
import sys

import pytest

import ablation


class Terminal(StringIO):
    """Capture interactive stderr independently from redirected stdout."""

    def isatty(self) -> bool:
        """Emulate an attached terminal."""
        return True


@pytest.fixture
def terminal(tmp_path: Path, monkeypatch):
    """Provide two fresh sites including one directory with spaces."""
    monkeypatch.chdir(tmp_path)
    for name in ("one", "two sites"):
        source = Path("Datasets") / name / "Stacking/sample_Results.csv"
        source.parent.mkdir(parents=True)
        source.write_text("model_name,accuracy\nprobe,0.5\n")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    return Terminal()


def test_completion(terminal, capsys, monkeypatch):
    """Show colored measurements once and keep normal stdout empty on a TTY."""
    monkeypatch.setattr(sys, "stderr", terminal)
    assert ablation.main(["--no-plots", "--no-progress"]) == 0
    log = terminal.getvalue()
    assert "\033[92mAblation completed\033[0m" in log and "\033[96m2 datasets" in log
    assert log.count("Ablation completed") == 1 and "% CPU" in log and "MiB sampled peak" in log
    assert "\r" not in log and not capsys.readouterr().out


def test_redirected_summary(terminal, monkeypatch, capsys):
    """Keep pipes escape-free and preserve JSON records only on verbose runs."""
    monkeypatch.setattr(sys, "stderr", StringIO())
    assert ablation.main(["--no-plots", "--no-resource-monitoring"]) == 0
    assert capsys.readouterr().out == "Ablation completed · 2 datasets\n"
    assert ablation.main(["--no-plots", "--verbose"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["observations"] for row in rows] == [1, 1]
    assert "\033" not in sys.stderr.getvalue()
