"""Exercise retirement exclusively on isolated publications."""

import json
from pathlib import Path

import pytest

import ablation
from utils.ablation.snapshots import cleanup
from utils.ablation.snapshots.inventory import inventory
from utils.ablation.snapshots.retention import Retention

ROOT = Path("Datasets/A/ablation")


def publish(*args: str) -> str:
    """Create one fresh publication and return its active ID."""
    assert ablation.main(["--force", "--no-plots", "--quiet", *args]) == 0
    return json.loads((ROOT / "current.json").read_bytes())["snapshot"]


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch) -> None:
    """Keep every generated file under a disposable working directory."""
    monkeypatch.chdir(tmp_path)
    stage = ROOT.parent / "Stacking"
    stage.mkdir(parents=True)
    (stage / "probe_Results.csv").write_text("model_name,accuracy\nprobe,0.5\n")


def versions() -> set[str]:
    """Require the remaining scientific reports to be internally consistent."""
    rows = inventory([ROOT])
    assert all(not row.errors for row in rows)
    return {row.version for row in rows}


def test_manual_pins_and_history(capsys) -> None:
    """Preserve pinned history in addition to the latest valid generations."""
    ids = [publish("--no-auto-cleanup") for _ in range(5)]
    assert ablation.main(["--pin", "--snapshot-id", ids[0]]) == 0
    assert ablation.main(["--cleanup-dry-run"]) == 0
    assert (
        len([r for r in capsys.readouterr().out.splitlines() if json.loads(r)["retention_status"] == "eligible"]) == 1
    )
    assert versions() == set(ids)
    assert ablation.main(["--cleanup"]) == 0
    assert versions() == set(ids) - {ids[1]}
    assert ablation.main(["--unpin", "--snapshot-id", ids[0]]) == 0
    assert ablation.main(["--cleanup", "--retention-policy", "latest"]) == 0
    assert versions() == set(ids[-2:])
    history = ROOT / "maintenance" / "Cleanup_History.jsonl"
    records = list(map(json.loads, history.read_text().splitlines()))
    assert {r["snapshot_id"] for r in records} == set(ids[:3])
    assert all(r["reclaimed_bytes"] > 0 for r in records)


def test_legacy_and_automatic() -> None:
    """A missing registration never enrolls a pre-upgrade publication."""
    old = publish()
    (ROOT / "maintenance" / "retention.json").unlink()
    ids = [publish() for _ in range(4)]
    assert versions() == {old, *ids[-3:]}
    assert ablation.main(["--no-plots", "--keep-last", "2"]) == 0
    assert versions() == {old, *ids[-3:]}


def test_combined_pin_and_scope() -> None:
    """Protect a retained combined dependency even with a narrower manual selection."""
    other = Path("Datasets/B/Stacking")
    other.mkdir(parents=True)
    (other / "probe_Results.csv").write_text("model_name,accuracy\nprobe,0.625\n")
    old = publish()
    joint = Path("Datasets/ablation")
    combined = json.loads((joint / "current.json").read_bytes())["snapshot"]
    assert ablation.main(["--pin", "--snapshot-id", combined]) == 0
    ids = [publish() for _ in range(4)]
    assert versions() == {old, *ids[-3:]}
    assert ablation.main(["--cleanup", "--report-root", str(ROOT), "--keep-last", "1"]) == 0
    assert versions() == {old, *ids[-3:]}
    assert ablation.main(["--verify", "--quiet"]) == 0


@pytest.mark.parametrize("policy", ["age", "hybrid", "size", "disabled", "manual"])
def test_limits(policy: str) -> None:
    """Apply manual caps while preserving a two-generation floor."""
    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    args = ["--retention-policy", policy, "--max-age-days", "0.00000001", "--max-size-mb", "0.0001", "--keep-last", "1"]
    assert ablation.main(["--cleanup", *args]) == 0
    assert versions() == set(ids if policy == "disabled" else ids[-2:])
    if policy in ("size", "hybrid"):
        records = json.loads((ROOT / "maintenance" / "Snapshot_Retention.json").read_bytes())
        assert all(r["unmet_bytes"] > 0 for r in records)


@pytest.mark.parametrize("status", ["moving", "committed"])
def test_interruption(monkeypatch, status: str) -> None:
    """Simulate a process exit after quarantine or during physical removal."""
    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    original = cleanup._unlink_verified
    rename = Path.rename

    def fail_move(path, target):
        result = rename(path, target)
        if path.name.endswith("-" + ids[0]):
            raise InterruptedError("interrupted")
        return result

    def fail_unlink(target, files, identity):
        original(target, files[:1], identity)
        raise InterruptedError("interrupted")

    with monkeypatch.context() as patch:
        if status == "moving":
            patch.setattr(Path, "rename", fail_move)
        else:
            patch.setattr(cleanup, "_unlink_verified", fail_unlink)
        assert ablation.main(["--cleanup"]) == 2
    assert ablation.main(["--cleanup-dry-run"]) == 2
    assert ablation.main(["--cleanup"]) == 0
    assert versions() == set(ids[-3:])
    assert ablation.main(["--cleanup"]) == 0
    assert len((ROOT / "maintenance" / "Cleanup_History.jsonl").read_text().splitlines()) == 1


def test_maintenance_failure(monkeypatch, capsys) -> None:
    """An exhausted disk cannot turn completed publication into an analysis failure."""

    def fail(*args, **kwargs):
        raise OSError("no space")

    monkeypatch.setattr(cleanup, "register", fail)
    assert publish() in versions()
    assert "maintenance failed" in capsys.readouterr().err


def test_unsafe_state() -> None:
    """Prevent redirected maintenance and reject impossible configuration."""
    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    path = ROOT / "maintenance" / "pinned_snapshots.json"
    path.symlink_to((ROOT / "current.json").absolute())
    assert ablation.main(["--cleanup"]) == 2
    assert versions() == set(ids)
    with pytest.raises(ValueError):
        Retention(policy="size")
    with pytest.raises(ValueError):
        Retention(protect_referenced_snapshots=False)


def test_lost_pin_metadata() -> None:
    """The registration also protects pins if the separate pin index is lost."""
    old = publish()
    assert ablation.main(["--pin", "--snapshot-id", old]) == 0
    (ROOT / "maintenance" / "pinned_snapshots.json").unlink()
    ids = [publish() for _ in range(4)]
    assert versions() == {old, *ids[-3:]}


def test_history_corruption_blocks_removal() -> None:
    """Refuse to commit a removal without a usable audit trail."""
    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    (ROOT / "maintenance" / "Cleanup_History.jsonl").write_text("incomplete")
    assert ablation.main(["--cleanup"]) == 2
    assert versions() == set(ids)


def test_redirect_after_validation(tmp_path: Path) -> None:
    """A swapped quarantine ancestor cannot redirect an unlink to an unrelated file."""
    target = tmp_path / "target"
    target.mkdir()
    identity = target.stat()
    target.rename(tmp_path / "old")
    other = tmp_path / "other"
    other.mkdir()
    (other / "file").write_text("preserve")
    target.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError):
        cleanup._unlink_verified(target, [target / "file"], identity)
    assert (other / "file").read_text() == "preserve"


def test_relocated_registration() -> None:
    """An enrollment at another root in the same publication never authorizes removal."""
    other = Path("Datasets/B/Stacking")
    other.mkdir(parents=True)
    (other / "probe_Results.csv").write_text("model_name,accuracy\nprobe,0.625\n")
    old = publish("--no-cross-dataset")
    publish("--no-cross-dataset", "--no-auto-cleanup")
    source = next(row.folder for row in inventory([ROOT]) if row.version == old)
    moved = other.parent / "ablation" / source.name
    source.rename(moved)
    assert ablation.main(["--cleanup"]) == 2
    assert moved.is_dir()


def test_budget_overflow() -> None:
    """Reject an unrepresentable budget before starting publication."""
    assert ablation.main(["--max-size-mb", "1e308"]) == 2
    assert not ROOT.exists()


def test_lease_blocks_cleanup() -> None:
    """A managed reader holding the refresh lease excludes a simultaneous cleaner."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from utils.ablation.snapshots.commands import leases

    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    started = Event()

    def remove() -> int:
        started.set()
        return ablation.main(["--cleanup", "--quiet"])

    with ThreadPoolExecutor(max_workers=1) as pool:
        with leases([ROOT]):
            job = pool.submit(remove)
            assert started.wait(timeout=3)
            with pytest.raises(TimeoutError):
                job.result(timeout=0.2)
            assert versions() == set(ids)
        assert job.result(timeout=5) == 0
    assert versions() == set(ids[-3:])


def test_size_order(monkeypatch) -> None:
    """Resolve age order before UUID order when limiting logical bytes."""
    from types import SimpleNamespace

    from utils.ablation import reporting
    from utils.ablation.snapshots.registry import registrations

    versions_in_order = iter(["f" * 32, "e" * 32, "d" * 32, "c" * 32])
    monkeypatch.setattr(reporting, "uuid4", lambda: SimpleNamespace(hex=next(versions_in_order)))
    ids = [publish("--no-auto-cleanup")]
    (ROOT.parent / "Stacking" / "more_Results.csv").write_text(
        "model_name,accuracy\n" + "".join(f"method-{i},0.75\n" for i in range(5))
    )
    ids.extend(publish("--no-auto-cleanup") for _ in range(3))
    data = registrations([ROOT])
    assert data[ids[0]].created < data[ids[1]].created
    sizes = {row.version: row.size_bytes for row in inventory([ROOT])}
    assert sizes[ids[1]] > sizes[ids[0]]
    # Removing the second first would satisfy this limit and strand the oldest.
    budget = sum(sizes.values()) - sizes[ids[0]] - 1
    assert ablation.main(["--cleanup", "--retention-policy", "size", "--max-size-mb", str(budget / 1024**2)]) == 0
    assert versions() == set(ids[2:])


@pytest.mark.parametrize("nested", [False, True])
def test_mixed_unmanaged_history(nested: bool) -> None:
    """Preserve genuine legacy generations and unrelated folders during actual cleanup."""
    from utils.stacking.statistics_identity import token

    old = publish()
    (row,) = inventory([ROOT])
    legacy = (ROOT / "snapshots" if nested else ROOT) / old
    legacy.parent.mkdir(exist_ok=True)
    row.folder.rename(legacy)
    path = legacy / "manifest.json"
    manifest = json.loads(path.read_bytes())
    del manifest["published_at"]
    path.write_text(json.dumps(manifest))
    pointer = ROOT / "current.json"
    record = json.loads(pointer.read_bytes())
    del record["locator"]
    pointer.write_text(json.dumps(dict(record, digest=token(manifest))))
    (ROOT / "maintenance" / "retention.json").unlink()
    assert versions() == {old}
    assert ablation.main(["--verify"]) == 0
    extras = [ROOT / ("f" * 32), ROOT / ("2025-02-29-00h-00m-00s-" + old), ROOT / "other"]
    for folder in extras:
        folder.mkdir()
        (folder / "keep").write_bytes(b"unrelated")
    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    assert ablation.main(["--cleanup-dry-run"]) == 0
    assert versions() == {old, *ids}
    assert ablation.main(["--cleanup"]) == 0
    assert versions() == {old, *ids[-3:]}
    assert all((folder / "keep").read_bytes() == b"unrelated" for folder in extras)
    assert legacy.is_dir()


@pytest.mark.parametrize("redirect", ["quarantine", "source"])
def test_recovery_refuses_redirects(redirect: str, tmp_path: Path) -> None:
    """Never restore through substituted journal paths or change a redirected directory."""
    from utils.ablation.snapshots.registry import read, write

    publish("--no-auto-cleanup")
    (old,) = inventory([ROOT])
    publish("--no-auto-cleanup")
    target = ROOT / "maintenance" / ("quarantine-" + old.version)
    state = dict(version=old.version, digest=old.digest, status="moving")
    write(ROOT, "quarantine.json", state)
    untouched = tmp_path / "untouched"
    untouched.mkdir()
    file = untouched / "keep"
    file.write_bytes(b"unrelated")
    if redirect == "source":
        old.folder.rename(target)
        old.folder.symlink_to(untouched, target_is_directory=True)
    else:
        target.symlink_to(untouched, target_is_directory=True)
    assert ablation.main(["--cleanup"]) == 2
    assert read(ROOT, "quarantine.json") == state
    assert file.read_bytes() == b"unrelated"
    assert (target if redirect == "source" else old.folder).joinpath("manifest.json").is_file()


def test_malformed_enrollment_blocks_cleanup() -> None:
    """Even checksummed maintenance state cannot introduce a relative or absolute escape."""
    from utils.ablation.snapshots.registry import read, write

    ids = [publish("--no-auto-cleanup") for _ in range(4)]
    state = read(ROOT, "retention.json")
    state[ids[0]]["directory"] = "../" + state[ids[0]]["directory"]
    write(ROOT, "retention.json", state)
    assert ablation.main(["--cleanup-dry-run"]) == 2
    assert ablation.main(["--cleanup"]) == 2
    assert versions() == set(ids)
