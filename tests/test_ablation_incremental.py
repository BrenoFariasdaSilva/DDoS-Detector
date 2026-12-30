"""Exercise stable reads and recovery without touching production results."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import pytest

import ablation
from utils.ablation import incremental, reporting
from utils.ablation.configuration import resolve

DATA = "model_name,feature_set,execution_mode,accuracy\nexample,all,combined_files,0.5\n"
ARGS = ["--no-plots", "--workers", "2"]


@pytest.fixture
def source(tmp_path: Path, monkeypatch) -> Path:
    """Create an isolated result table with one historical record."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "Datasets/site/Stacking/run_Results.csv"
    path.parent.mkdir(parents=True)
    path.write_text(DATA)
    return path


def _current(root: Path = Path("Datasets/site/ablation")) -> Path:
    pointer = json.loads((root / "current.json").read_text())
    return root / pointer["locator"]["directory"]


def test_reuse_and_rebuild(source, monkeypatch, capsys):
    """Require a genuine analysis bypass and identical output for clean rebuilds."""
    assert ablation.main([*ARGS, "--verbose"]) == 0
    expected = json.loads(capsys.readouterr().out)
    original = _current()
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", lambda *args: pytest.fail("unexpected rebuild"))
        assert ablation.main([*ARGS, "--verbose"]) == 0
        log = capsys.readouterr()
        assert "Reusing verified reports" in log.err and json.loads(log.out) == expected
        assert _current() == original
    for extra in ("--force", "--no-incremental"):
        old = _current()
        assert ablation.main([*ARGS, extra]) == 0
        assert _current() != old
        for path in original.glob("*.json"):
            if path.name != "manifest.json":
                assert path.read_bytes() == (_current() / path.name).read_bytes()


def test_invalidation(source, monkeypatch):
    """Detect restored timestamps, additions, deletions, corruption and policy changes."""
    assert ablation.main(ARGS) == 0

    def changed(*args):
        before = _current()
        assert ablation.main([*ARGS, *args]) == 0
        assert _current() != before

    stamp = source.stat()
    source.write_text(DATA.replace("0.5", "0.6"))
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    changed()
    assert json.loads((_current() / "Observations.json").read_text())[0]["accuracy"] == 0.6
    extra = source.with_name("another_Results.csv")
    extra.write_text(DATA)
    changed()
    extra.unlink()
    changed()
    (_current() / "Observations.csv").write_text("damaged")
    changed()
    (_current() / "manifest.json").write_text("{")
    changed()
    monkeypatch.setattr(incremental, "_analysis", lambda: "new release")
    changed()
    changed("--metrics", "accuracy")
    Path("config.yaml").write_text("ablation: {statistics: {random_seed: 295}}")
    changed("--metrics", "accuracy")


def test_concurrent_append(source, monkeypatch):
    """Retry a moving source once, then defer without publishing a torn result."""
    assert ablation.main(ARGS) == 0
    initial = _current()
    stage = reporting._stage
    calls = []

    def append(*args):
        pointer = stage(*args)
        calls.append(pointer)
        with source.open("a") as stream:
            stream.write(f"new{len(calls)},all,combined_files,0.4\n")
        return pointer

    with monkeypatch.context() as patch:
        patch.setattr(reporting, "_stage", append)
        assert ablation.main([*ARGS, "--force"]) == 2
    assert len(calls) == 2 and _current() == initial
    assert list(initial.parent.glob("*s-*/manifest.json")) == [initial / "manifest.json"]
    assert ablation.main(ARGS) == 0
    assert len(json.loads((_current() / "Observations.json").read_text())) == 3


def test_overlapping_publishers(source, monkeypatch):
    """Expose the prior snapshot until the writer commits and the next reader reuses it."""
    options = resolve(ARGS)
    incremental.refresh(options)
    old = _current()
    source.write_text(DATA.replace("0.5", "0.3"))
    entered, release = Event(), Event()
    process = incremental.process
    calls = []

    def wait(*args):
        calls.append(1)
        entered.set()
        assert release.wait(10)
        return process(*args)

    monkeypatch.setattr(incremental, "process", wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(incremental.refresh, options)
        assert entered.wait(10)
        second = pool.submit(incremental.refresh, options)
        assert old == _current() and (old / "manifest.json").is_file()
        release.set()
        assert first.result() == second.result()
    assert len(calls) == 1 and _current() != old


def test_joint_recovery(source, monkeypatch):
    """Repair mixed generations after interruption between atomic pointer replacements."""
    other = Path("Datasets/two/Stacking/run_Results.csv")
    other.parent.mkdir(parents=True)
    other.write_text(DATA)
    joint = Path("Datasets/ablation")
    assert ablation.main(ARGS) == 0
    old = _current(joint)
    promote = reporting.promote

    def fail(root, pointer):
        if root.resolve() == joint.resolve():
            raise OSError("interrupted")
        promote(root, pointer)

    with monkeypatch.context() as patch:
        patch.setattr(reporting, "promote", fail)
        assert ablation.main([*ARGS, "--force"]) == 2
    assert _current(joint) == old
    assert ablation.main(ARGS) == 0 and _current(joint) != old
    for row in json.loads((_current(joint) / "Datasets.json").read_text()):
        assert _current(Path(row["dataset"]) / "ablation").name == row["publication"]["locator"]["directory"]


def test_archive_and_lock_safety(source):
    """Refresh changed archive members and refuse redirected lock files."""
    archive = Path("site.zip")
    args = [*ARGS, "--archive", str(archive), "--output-dir", "exports"]
    for value in ("0.5", "0.9"):
        with ZipFile(archive, "w") as handle:
            handle.writestr("site/Stacking/run_Results.csv", DATA.replace("0.5", value))
        assert ablation.main(args) == 0
        root = next(Path("exports/ablation/datasets").iterdir())
        assert json.loads((_current(root) / "Observations.json").read_text())[0]["accuracy"] == float(value)
    lock = root / ".refresh.lock"
    lock.unlink(missing_ok=True)
    lock.symlink_to(source)
    assert ablation.main(args) == 2 and source.read_text() == DATA


@pytest.mark.parametrize(
    "relative",
    [
        "utils/stacking/cache_identity.py",
        "utils/stacking/planning.py",
        "Dashboards/research/coverage.py",
        "Dashboards/research/identity.py",
        "Dashboards/analytics.py",
        "utils/ablation/coverage.py",
    ],
)
def test_shared_dependency_invalidation(relative, monkeypatch):
    """Distinguish scientific dependencies even when their file names coincide."""
    before = incremental._analysis()
    target = Path(incremental.__file__).parents[2] / relative
    digest = incremental._digest
    monkeypatch.setattr(incremental, "_digest", lambda path: "changed" if path == target else digest(path))
    assert incremental._analysis() != before


def test_first_publication_is_not_an_error(source, capsys):
    """A cold start stays quiet even in diagnostics, but corruption remains visible."""
    assert ablation.main([*ARGS, "--verbose"]) == 0
    log = capsys.readouterr().err
    assert "FileNotFoundError" not in log and "Skipping prior evidence" not in log
    assert "Rebuilding reports" not in log
    (_current() / "Observations.csv").write_text("damaged")
    assert ablation.main([*ARGS, "--verbose"]) == 0
    assert "Export checksum mismatch" in capsys.readouterr().err
