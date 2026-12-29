"""Protect dashboard scope, provenance and bounded report-only reads."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from Dashboards.catalog import discover
from Dashboards.incremental_index import discover_incremental
from Dashboards.research.ablation_source import Row, discover_reports, load_report


def _report(root: Path) -> Path:
    site = root / "Trial" / "Converted"
    version = "e" * 32
    folder = site / "ablation"
    data = folder / "snapshots" / version
    data.mkdir(parents=True)
    raw = site / "score.csv"
    raw.write_text("score\n0.5\n")
    rows: dict[str, list[Row]] = {
        "Effects": [dict(metric="accuracy", Mean=0.125)],
        "Source_Files": [dict(source="score.csv", errors=[])],
    }
    rows["Run_Coverage"] = [dict(status="partial")]
    manifest: Row = dict(
        schema="ablation-v1",
        snapshot=version,
        files={},
        tables={},
        datasets=[dict(dataset="Trial/Converted", observations=1, source_digest="a" * 64)],
    )
    for name, records in rows.items():
        payload = json.dumps(records).encode()
        (data / (name + ".json")).write_bytes(payload)
        manifest["files"][name + ".json"] = hashlib.sha256(payload).hexdigest()
        manifest["tables"][name] = dict(rows=len(records), columns=list(records[0]))
    encoded = json.dumps(manifest, sort_keys=True).encode()
    (data / "manifest.json").write_bytes(encoded)
    (folder / "current.json").write_text(
        json.dumps(dict(schema="ablation-v1", snapshot=version, digest=hashlib.sha256(encoded).hexdigest()))
    )
    return data


def test_report_discovery_and_integrity(tmp_path: Path) -> None:
    """Detect moved, modified and orphaned reports without indexing generated scores."""
    root = tmp_path / "results"
    data = _report(root)
    folder = "Trial/Converted/ablation"
    assert list(discover_reports(root, "All datasets")) == [folder]
    assert list(discover_reports(root, "Trial/Converted")) == [folder]
    assert not discover_reports(root, "Elsewhere")
    assert discover(root).examined == discover_incremental(root, tmp_path / "index").examined == 1
    snapshot = load_report(root, folder)
    assert not snapshot.freshness()
    assert snapshot.table("Effects")[0]["Mean"] == 0.125
    source = root / "Trial/Converted/score.csv"
    future = source.stat().st_mtime + 10
    os.utime(source, (future, future))
    assert "stale" in snapshot.freshness()
    (data / "Effects.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        snapshot.table("Effects")
    with pytest.raises(ValueError):
        snapshot.content("../current.json")
    (data / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        load_report(root, folder)


def test_invalid_pointer(tmp_path: Path) -> None:
    """Reject unexpected manifest paths before reading files."""
    data = _report(tmp_path)
    pointer = data.parents[1] / "current.json"
    pointer.write_text('{"schema":"ablation-v1","snapshot":"../other"}')
    with pytest.raises(ValueError, match="pointer"):
        load_report(tmp_path, "Trial/Converted/ablation")


def test_nullable_effects_and_nested_metrics() -> None:
    """Keep unsupported dispersion empty and project each paired metric once."""
    from Dashboards.research.ablation_source import evidence_frame

    frame = evidence_frame([{"spread": 0.25}, {"spread": ""}])
    assert frame["spread"].dtype.kind == "f" and frame["spread"].isna().sum() == 1
    expanded = evidence_frame([dict(deltas={"accuracy": 0.5, "fpr": -0.25})])
    assert expanded["Source row"].tolist() == [1, 1]
    assert expanded["Delta"].tolist() == [0.5, -0.25]


def test_optional_diagnostics_are_independent(tmp_path: Path) -> None:
    """Keep verified estimates available without presenting unverifiable auxiliary evidence."""
    data = _report(tmp_path)
    snapshot = load_report(tmp_path, "Trial/Converted/ablation")
    assert any("Partial evidence" in message for message in snapshot.diagnostics())
    (data / "Source_Files.json").write_text("[]")
    (data / "Run_Coverage.json").unlink()
    messages = snapshot.diagnostics()
    assert len(messages) == 2
    assert "Source Files unavailable" in messages[0] and "Run Coverage unavailable" in messages[1]
    assert snapshot.table("Effects")[0]["Mean"] == 0.125
    with pytest.raises(ValueError, match="checksum"):
        snapshot.table("Source_Files")
    with pytest.raises(FileNotFoundError):
        snapshot.table("Run_Coverage")


def test_large_effects_preflight_keeps_other_tables_readable(tmp_path: Path) -> None:
    """Check both budgets without parsing an oversized file or trusting its contents."""
    from Dashboards.readers import MAX_BYTES, MAX_ROWS

    data = _report(tmp_path)
    report = load_report(tmp_path, "Trial/Converted/ablation")
    assert not report.exceeds_budget("Effects")
    with (data / "Effects.json").open("r+b") as stream:
        stream.truncate(MAX_BYTES + 1)
    assert report.exceeds_budget("Effects")
    assert not report.exceeds_budget("Run_Coverage")
    assert report.table("Run_Coverage") == [{"status": "partial"}]
    with pytest.raises(ValueError):
        report.table("Effects")
    (data / "Effects.json").unlink()
    assert not report.exceeds_budget("Effects")
    with pytest.raises(FileNotFoundError):
        report.table("Effects")
    report.manifest["tables"]["Effects"]["rows"] = MAX_ROWS + 1
    assert report.exceeds_budget("Effects")


def test_indexed_pages_and_integrity(tmp_path: Path) -> None:
    """Verify whole-file integrity before paging and reject stale sessions."""
    from Dashboards.research.ablation_index import ReportIndex
    from Dashboards.research.ablation_source import evidence_frame

    folder = _report(tmp_path)
    snap = load_report(tmp_path, "Trial/Converted/ablation")
    file = folder / "Effects.json"
    row = dict(metric="accuracy", Mean=0.5, pairs=[dict(run=7)], datasets=["First", "Second"])
    payload = json.dumps([row] * 50001).encode()
    file.write_bytes(payload)
    snap.manifest["tables"]["Effects"].update(rows=50001, columns=list(row))
    assert snap.exceeds_budget("Effects")
    with pytest.raises(ValueError, match="budget"):
        snap.table("Effects")
    with pytest.raises(ValueError, match="checksum"):
        ReportIndex(snap, "Effects")
    snap.manifest["files"][file.name] = hashlib.sha256(payload).hexdigest()
    index = ReportIndex(snap, "Effects")
    try:
        assert index.choices()["paired_run"] == ["7"]
        total, page = index.query({"datasets": "Second", "paired_run": "7"}, "ACCURACY", 501)
        assert total == 50001 and page == [(50001, row)]
        assert evidence_frame([row], [page[0][0]])["Source row"].tolist() == [50001]
        assert index.query({"metric": "' OR 1=1"}, "", 1) == (0, [])
        with pytest.raises(ValueError):
            index.query({}, "", 0)
        file.write_bytes(b"[]")
        with pytest.raises(ValueError, match="changed"):
            index.choices()
    finally:
        index.close()


@pytest.mark.parametrize("payload", [b"[{},]", b"[", b"[{}] null", b"[]", b"[1]", b'[{"extra":1}]'])
def test_invalid_index(tmp_path: Path, payload: bytes) -> None:
    """Reject malformed, incomplete and unexpected records even with a matching checksum."""
    from Dashboards.research.ablation_index import ReportIndex

    data = _report(tmp_path)
    snap = load_report(tmp_path, "Trial/Converted/ablation")
    (data / "Effects.json").write_bytes(payload)
    snap.manifest["files"]["Effects.json"] = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError):
        ReportIndex(snap, "Effects")


def test_csv_index_and_link_rejection(tmp_path: Path) -> None:
    """Verify CSV quoting, physical path checks and bounded expansion."""
    from Dashboards.research.ablation_index import ReportIndex
    from Dashboards.research.ablation_source import evidence_frame

    data = _report(tmp_path)
    snap = load_report(tmp_path, "Trial/Converted/ablation")
    del snap.manifest["files"]["Effects.json"]
    file = data / "Effects.csv"
    payload = b'metric,Mean\n"line\nbreak",0.1\n'
    file.write_bytes(payload)
    snap.manifest["files"][file.name] = hashlib.sha256(payload).hexdigest()
    index = ReportIndex(snap, "Effects")
    try:
        assert index.query({}, "", 1)[1][0][1]["metric"] == "line\nbreak"
    finally:
        index.close()
    file.rename(tmp_path / "other")
    file.symlink_to(tmp_path / "other")
    with pytest.raises((OSError, ValueError)):
        ReportIndex(snap, "Effects")
    with pytest.raises(ValueError):
        evidence_frame([dict(deltas={str(i): 1 for i in range(50001)})])


def test_direct_legacy_report(tmp_path: Path) -> None:
    """Discover and verify direct hash folders without guessing among legacy duplicates."""
    data = _report(tmp_path)
    folder = data.parents[1]
    direct = data.rename(folder / data.name)
    relative = folder.relative_to(tmp_path).as_posix()
    assert list(discover_reports(tmp_path, "All datasets")) == [relative]
    report = load_report(tmp_path, relative)
    assert tmp_path / report.directory == direct
    assert report.table("Effects")[0]["Mean"] == 0.125
    data.mkdir()
    with pytest.raises(ValueError):
        load_report(tmp_path, relative)


def test_timestamped_report_binding(tmp_path: Path) -> None:
    """Bind exports and indexes to the exact verified generation across pointer changes."""
    from shutil import copytree

    from Dashboards.research.ablation_index import ReportIndex

    legacy = _report(tmp_path)
    folder = legacy.parents[1]
    relative = folder.relative_to(tmp_path).as_posix()
    pointer = folder / "current.json"
    original = pointer.read_bytes()
    target = copytree(legacy, folder / f"2024-02-29-00h-00m-01s-{legacy.name}")
    manifest = target / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    meta["published_at"] = "2024-02-29T00:00:01+00:00"
    encoded = json.dumps(meta, sort_keys=True).encode()
    manifest.write_bytes(encoded)
    current = json.loads(original)
    current.update(locator=dict(version=1, directory=target.name), digest=hashlib.sha256(encoded).hexdigest())
    pointer.write_text(json.dumps(current))
    assert list(discover_reports(tmp_path, "All datasets")) == [relative]
    report = load_report(tmp_path, relative)
    assert tmp_path / report.directory == target
    pointer.write_bytes(original)
    previous = load_report(tmp_path, relative)
    assert previous.version == report.version and previous.directory != report.directory
    (legacy / "Effects.json").unlink()
    assert not report.freshness() and not report.exceeds_budget("Effects")
    assert report.table("Effects")[0]["Mean"] == 0.125
    index = ReportIndex(report, "Effects")
    try:
        assert index.query({}, "", 1)[1][0][1]["Mean"] == 0.125
    finally:
        index.close()
    current["locator"]["directory"] = "../" + target.name
    pointer.write_text(json.dumps(current))
    with pytest.raises(ValueError):
        load_report(tmp_path, relative)
