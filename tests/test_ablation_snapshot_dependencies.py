"""Exercise scoped inspection with real v1 publication fixtures."""

import json
from pathlib import Path
import shutil

import pytest
from filelock import FileLock, Timeout

import ablation
from utils.ablation.snapshots.commands import leases
from utils.ablation.snapshots.inventory import inventory
from utils.ablation.snapshots.layout import resolve


@pytest.fixture
def reports(tmp_path: Path, monkeypatch) -> list[Path]:
    """Generate two independent roots and a referring combined publication."""
    monkeypatch.chdir(tmp_path)
    sites = [Path("Datasets") / name for name in ("Site A", "Site B")]
    for site in sites:
        stage = site / "Stacking"
        stage.mkdir(parents=True)
        (stage / "example_Results.csv").write_text(
            "model_name,feature_set,execution_mode,accuracy\nexample,all,combined_files,0.5\n"
        )
    assert ablation.main(["--no-plots"]) == 0
    return [site / "ablation" for site in [*sites, Path("Datasets")]]


def test_storage_and_leases(reports: list[Path]) -> None:
    """Verify exact references, logical bytes, output isolation and lock ownership."""
    rows = inventory(reports)
    assert len(rows) == 3 and all(row.current and not row.errors for row in rows)
    assert [row.referenced for row in rows] == [True, True, False]
    assert len(rows[-1].references) == 2
    with leases(reports):
        with pytest.raises(Timeout):
            FileLock(str(reports[0] / ".refresh.lock")).acquire(timeout=0)
    assert ablation.main(["--storage"]) == 0
    for row in rows:
        files = list(row.folder.iterdir())
        assert row.size_bytes == sum(file.stat().st_size for file in files)
        assert row.file_count == len(files)
        folder = row.root / "maintenance"
        (saved,) = json.loads((folder / "Storage_Inventory.json").read_bytes())
        assert saved["version"] == row.version and saved["size_bytes"] == row.size_bytes
        assert (folder / "Storage_Inventory.csv").is_file()


def test_invalid_dependency(reports: list[Path]) -> None:
    """Fail closed on missing destinations, ambiguous identities and corrupt evidence."""
    single, other, combined = reports
    assert inventory([combined])[0].errors
    clone = single.parent / "copy"
    shutil.copytree(single, clone)
    assert all(row.errors for row in inventory([single, clone]))
    export = inventory([other])[0].folder / "Observations.json"
    export.write_bytes(b"[]")
    rows = inventory(reports)
    assert rows[1].errors and rows[2].errors
    before = {p: p.read_bytes() for p in (single / "maintenance").iterdir()}
    assert ablation.main(["--storage"]) == 2
    assert {p: p.read_bytes() for p in (single / "maintenance").iterdir()} == before


def test_unsafe_references(reports: list[Path]) -> None:
    """Reject pointer traversal and symlinked exports without following either."""
    root = reports[0]
    export = inventory([root])[0].folder / "Observations.json"
    export.unlink()
    export.symlink_to((root / "current.json").absolute())
    assert ablation.main(["--verify"]) == 2
    pointer = root / "current.json"
    record = json.loads(pointer.read_bytes())
    pointer.write_text(json.dumps(dict(record, snapshot="../elsewhere")))
    assert ablation.main(["--snapshots"]) == 2


def test_explicit_scope(reports: list[Path]) -> None:
    """Honor a repeated CLI root over a selected configuration without reading results."""
    root = reports[0]
    Path("settings.yaml").write_text("ablation:\n  inventory:\n    report_roots: [missing]\n")
    args = ["--config", "settings.yaml", "--verify"]
    assert ablation.main(args) == 2
    assert ablation.main([*args, "--report-root", str(root)]) == 0
    assert ablation.main(["--report-root", str(root)]) == 2


def test_unmanaged_root(tmp_path: Path) -> None:
    """A mistaken destination must not initialize an unrelated directory."""
    assert ablation.main(["--verify", "--report-root", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())


def test_self_reference(reports: list[Path]) -> None:
    """Reject a self edge even if the enclosing pointer was recomputed."""
    from utils.stacking.statistics_identity import token

    root = reports[-1]
    pointer = root / "current.json"
    record = json.loads(pointer.read_bytes())
    path = resolve(root, record) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["datasets"][0]["publication"] = record
    path.write_text(json.dumps(manifest))
    pointer.write_text(json.dumps(dict(record, digest=token(manifest))))
    assert inventory(reports)[-1].errors


def test_scoped_custom_storage(reports: list[Path]) -> None:
    """Explicit dataset selection must not write inventories to other publications."""
    from utils.stacking.statistics_identity import token

    assert ablation.main(["--output-dir", "custom", "--no-plots"]) == 0
    Path("config.yaml").write_text("ablation:\n  enabled: false\n  inventory:\n    report_roots: [missing]\n")
    args = ["--output-dir", "custom", "--dataset-path", str(reports[0].parent)]
    before = {p: p.read_bytes() for p in Path("custom").rglob("maintenance/*")}
    assert ablation.main(["--storage", *args]) == 0
    root = Path("custom/ablation/datasets") / token(str(reports[0].parent.resolve()))
    after = {p: p.read_bytes() for p in Path("custom").rglob("maintenance/*")}
    assert all(after[p] == raw for p, raw in before.items())
    assert set(after) - set(before) == {root / "maintenance" / f"Storage_Inventory.{ext}" for ext in ("json", "csv")}
    assert ablation.main(["--verify"]) == 2
    assert ablation.main(["--verify", *args, "--report-root", str(root)]) == 2


def test_manifest_only_and_malformed_table(reports: list[Path]) -> None:
    """Support disabled exports while refusing invalid table metadata."""
    from utils.stacking.statistics_identity import token

    flags = ("csv", "json", "markdown", "latex")
    Path("config.yaml").write_text("ablation:\n  reporting:\n" + "".join(f"    export_{k}: false\n" for k in flags))
    assert ablation.main(["--no-plots"]) == 0
    assert ablation.main(["--verify"]) == 0
    root = reports[0]
    pointer = root / "current.json"
    record = json.loads(pointer.read_bytes())
    path = resolve(root, record) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    assert manifest["files"] == {}
    manifest["tables"]["Datasets"] = None
    path.write_text(json.dumps(manifest))
    pointer.write_text(json.dumps(dict(record, digest=token(manifest))))
    assert ablation.main(["--verify"]) == 2


def test_repeated_identity(reports: list[Path]) -> None:
    """Resolve exact references while refusing ambiguous hash-only maintenance."""
    from datetime import UTC, datetime

    from utils.ablation.snapshots.layout import publication

    first = reports[0]
    original = inventory([first])[0]
    copy, instant = publication(first, original.version, datetime(2000, 2, 29, tzinfo=UTC))
    shutil.copytree(original.folder, copy)
    path = copy / "manifest.json"
    manifest = json.loads(path.read_bytes())
    path.write_text(json.dumps(dict(manifest, published_at=instant)))
    rows = inventory(reports)
    assert all(not row.errors for row in rows)
    assert [row.folder for row in rows if row.current and row.root == first] == [original.folder]
    assert [row.folder for row in rows if row.referenced and row.root == first] == [original.folder]
    assert ablation.main(["--pin", "--snapshot-id", original.version]) == 2
    assert ablation.main(["--cleanup"]) == 2
    assert original.folder.is_dir() and copy.is_dir()


def test_misdirected_dependency(reports: list[Path]) -> None:
    """Never resolve a wrong locator through an otherwise valid identity and digest."""
    from utils.stacking.statistics_identity import token

    joint = reports[-1]
    pointer = joint / "current.json"
    record = json.loads(pointer.read_bytes())
    path = resolve(joint, record) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    ref = manifest["datasets"][0]["publication"]
    ref["locator"]["directory"] = "2000-02-29-00h-00m-00s-" + ref["snapshot"]
    path.write_text(json.dumps(manifest))
    pointer.write_text(json.dumps(dict(record, digest=token(manifest))))
    assert inventory(reports)[-1].errors
    assert ablation.main(["--cleanup"]) == 2


def test_missing_current_is_not_skipped(reports: list[Path]) -> None:
    """Independent valid publications cannot hide an orphaned generation."""
    from Dashboards.research.ablation_source import discover_reports, load_report

    root = Path("Datasets").resolve()
    first, _, joint = reports
    (joint / "current.json").unlink()
    unrelated = root / "unused/ablation" / ("b" * 32)
    unrelated.mkdir(parents=True)
    assert ablation.main(["--verify"]) == 2
    found = discover_reports(root, "All datasets")
    assert set(found) == {r.resolve().relative_to(root).as_posix() for r in reports}
    with pytest.raises((OSError, ValueError)):
        load_report(root, "ablation")
    assert load_report(root, first.resolve().relative_to(root).as_posix()).version
