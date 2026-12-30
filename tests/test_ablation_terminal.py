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
    stream = StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    assert ablation.main(["--no-plots", "--no-resource-monitoring"]) == 0
    assert capsys.readouterr().out == "Ablation completed · 2 datasets\n"
    assert ablation.main(["--no-plots", "--verbose"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["observations"] for row in rows] == [1, 1]
    assert "\033" not in stream.getvalue()


def test_live_progress(terminal, monkeypatch, capsys):
    """Use one updating line and show ETA only for the dataset pass."""
    monkeypatch.setattr(sys, "stderr", terminal)
    assert ablation.main(["--no-plots"]) == 0
    log = terminal.getvalue()
    assert "\r" in log and "Analyzing" in log and "two sites" in log
    assert "2/2" in log and "ETA 00:" in log and "1/2" in log and "Publishing reports" in log
    assert "FileNotFoundError" not in log and "ablation: Analyzing" not in log
    assert log.count("\n") == 1 and not capsys.readouterr().out


def test_quiet_and_color_opt_out(terminal, monkeypatch, capsys):
    """Quiet runs emit nothing and NO_COLOR keeps interactive updates readable."""
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setenv("NO_COLOR", "1")
    assert ablation.main(["--no-plots", "--quiet"]) == 0
    assert not terminal.getvalue() and not capsys.readouterr().out
    assert ablation.main(["--no-plots"]) == 0
    assert "Reusing verified reports" in terminal.getvalue() and "\033" not in terminal.getvalue()


def test_progress_cleanup(terminal, monkeypatch):
    """Refresh during a slow operation and stop even when it fails."""
    import threading
    from utils.ablation.resources.terminal import Progress
    from utils.ablation.configuration import resolve

    monkeypatch.setattr(sys, "stderr", terminal)
    refreshed = threading.Event()
    with pytest.raises(OSError, match="interrupted"):
        with Progress(resolve([])) as progress:
            progress.dataset("sample", 0, 1)
            progress.bar.refresh = refreshed.set
            assert refreshed.wait(5)
            raise OSError("interrupted")
    assert not any(thread.name == "ablation-progress" for thread in threading.enumerate())


def test_disabled_tqdm(terminal, monkeypatch):
    """A disabled tqdm instance has no display state or refresh thread."""
    from functools import partial
    import tqdm

    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setattr(tqdm, "tqdm", partial(tqdm.tqdm, disable=True))
    assert ablation.main(["--no-plots"]) == 0
    assert "Ablation completed" in terminal.getvalue() and "\r" not in terminal.getvalue()
