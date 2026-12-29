"""Exercise publication boundaries under a fixed clock in isolated result roots."""

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from uuid import uuid4

import pytest

import ablation
from utils.ablation import incremental, reporting
from utils.ablation.snapshots import layout
from utils.stacking.statistics_identity import token


@pytest.mark.parametrize(
    "instant, prefix",
    [
        ("2024-03-01T00:05:08+01:00", "2024-02-29-23h-05m-08s"),
        ("2026-12-31T23:59:59.999999+00:00", "2026-12-31-23h-59m-59s"),
        ("2027-01-01T00:00:00+00:00", "2027-01-01-00h-00m-00s"),
    ],
)
def test_utc_name(tmp_path, instant, prefix):
    """Use an exact canonical token and one timezone-aware instant."""
    version = uuid4().hex
    path, stamp = layout.publication(tmp_path, version, datetime.fromisoformat(instant))
    assert path == tmp_path / f"{prefix}-{version}"
    assert datetime.fromisoformat(stamp).utcoffset() == timedelta(0)
    layout.validate(path, dict(snapshot=version, published_at=stamp))


@pytest.mark.parametrize(
    "prefix",
    [
        "2023-02-29-00h-00m-00s",
        "2025-10-04-24h-00m-00s",
        "2025-01-01-00h-0m-00s",
        "../2024-02-29-00h-00m-00s",
        "/2024-02-29-00h-00m-00s",
        "2024-02-29-00h-00m-00sZ",
    ],
)
def test_invalid_locator(prefix):
    """Invalid locators cannot fall back to another copy of the ID."""
    version = uuid4().hex
    pointer = dict(snapshot=version, locator=dict(version=1, directory=f"{prefix}-{version}"))
    with pytest.raises(ValueError):
        layout.locator(pointer)


def test_exact_resolution(tmp_path):
    """Reject missing, redirected, misdated and ambiguously located reports."""
    version = uuid4().hex
    folder, stamp = layout.publication(tmp_path, version, datetime.now(UTC))
    pointer = dict(snapshot=version, locator=dict(version=1, directory=folder.name))
    with pytest.raises(ValueError):
        layout.resolve(tmp_path, pointer)
    legacy = tmp_path / version
    legacy.mkdir()
    (legacy / "manifest.json").write_text("{}")
    folder.symlink_to(legacy)
    with pytest.raises(ValueError):
        layout.resolve(tmp_path, pointer)
    with pytest.raises(ValueError):
        layout.validate(folder, json.loads("[]"))
    with pytest.raises(ValueError):
        layout.validate(folder, dict(snapshot=version, published_at=stamp + "Z"))
    with pytest.raises(ValueError):
        layout.locator(dict(pointer, snapshot=uuid4().hex))
    (tmp_path / "snapshots" / version).mkdir(parents=True)
    with pytest.raises(ValueError):
        layout.resolve(tmp_path, dict(snapshot=version))


@pytest.mark.parametrize("nested", [False, True])
def test_legacy_hit(tmp_path, monkeypatch, nested):
    """Verify old metadata in place and upgrade only on explicit publication."""
    monkeypatch.chdir(tmp_path)
    source = Path("Datasets/site/Stacking/sample_Results.csv")
    source.parent.mkdir(parents=True)
    source.write_text("model_name,accuracy\nprobe,0.5\n")
    args = ["--no-plots"]
    assert ablation.main(args) == 0
    root = source.parent.parent / "ablation"
    current = root / "current.json"
    pointer = json.loads(current.read_bytes())
    old = (root / "snapshots" if nested else root) / pointer["snapshot"]
    old.parent.mkdir(exist_ok=True)
    (root / pointer.pop("locator")["directory"]).rename(old)
    manifest = old / "manifest.json"
    data = json.loads(manifest.read_bytes())
    del data["published_at"]
    manifest.write_text(json.dumps(data))
    current.write_text(json.dumps(dict(pointer, digest=token(data))))
    (root / "maintenance/retention.json").unlink()
    before = current.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", lambda *args: pytest.fail("recomputed verified evidence"))
        assert ablation.main(args) == 0
    assert current.read_bytes() == before
    assert ablation.main([*args, "--force"]) == 0
    assert layout.resolve(root, json.loads(current.read_bytes())).parent == root
    assert manifest.is_file()


def test_collision_and_rollback(tmp_path, monkeypatch):
    """A clock regression cannot override the pointer, and a collision fails safely."""
    monkeypatch.chdir(tmp_path)
    source = Path("Datasets/site/Stacking/sample_Results.csv")
    source.parent.mkdir(parents=True)
    source.write_text("model_name,accuracy\nprobe,0.5\n")
    args = ["--no-plots", "--force"]
    root = source.parent.parent / "ablation"
    current = root / "current.json"
    clock = datetime(2027, 1, 1, tzinfo=UTC)

    class Clock:
        @staticmethod
        def now(zone):
            assert zone == UTC
            return clock

    monkeypatch.setattr(reporting, "datetime", Clock)
    first, second, third = uuid4(), uuid4(), uuid4()
    ids = iter([first, first, second, third])
    monkeypatch.setattr(reporting, "uuid4", lambda: next(ids))
    assert ablation.main(args) == 0
    original = current.read_bytes()
    assert (root / f"2027-01-01-00h-00m-00s-{first.hex}/manifest.json").is_file()
    assert ablation.main(args) == 2
    assert current.read_bytes() == original
    assert ablation.main(args) == 0
    clock -= timedelta(seconds=1)
    assert ablation.main(args) == 0
    assert layout.resolve(root, json.loads(current.read_bytes())).name == f"2026-12-31-23h-59m-59s-{third.hex}"
    assert not (root / "snapshots").exists()
    assert not list(root.glob(".stage-*"))
