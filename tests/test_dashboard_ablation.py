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
