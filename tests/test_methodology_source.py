"""Read-only methodology source contracts."""

import csv
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from Dashboards.catalog import discover
from Dashboards.readers import ArtifactError
from Dashboards.research.methodology_source import load_source, load_source_with_audit, source_options
from Dashboards.research import methodology_source


def _cache(path: Path, *, run=1, score="0.8", attack="[]"):
    row = dict(
        dataset="test",
        execution_mode="separate_files",
        data_source="Original",
        experiment_mode="original_only",
        augmentation_ratio="0.0",
        attack_types_combined=attack,
        feature_set="Full Features",
        model_name="RF",
        hyperparameter_mode="Default Hyperparameters",
        experiment_run=str(run),
        cv_method="split",
        n_samples_test="100",
        weighted_f1_score=score,
        accuracy="0.9",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_cache_family_is_read_only_and_run_scoped(tmp_path):
    cache = tmp_path / "dataset" / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    first = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    second = cache / "CACHE_A-Stacking_Classifiers_Results_Run_2.csv"
    _cache(first)
    _cache(second, run=2, score="0.85")
    (cache / "CACHE_A-Stacking_Classifiers_Results_Run_2.csv.bak").write_text("ignored")
    (cache / "classification_report.csv").write_text("label,precision,recall,f1-score\n")
    nested = cache / "Run-1-Confusion-Matrix"
    nested.mkdir()
    (nested / "classification_report.csv").write_text("label,precision,recall,f1-score\n")
    before = {path.name: path.read_bytes() for path in cache.iterdir() if path.is_file()}
    options = source_options(discover(tmp_path).artifacts)
    assert len(options) == 1 and options[0][2] == "cache"
    rows = load_source(tmp_path, options[0][1])
    assert [(row["experiment_run"], row["weighted_f1_score"]) for row in rows] == [(1, "0.8"), (2, "0.85")]
    audited = load_source_with_audit(tmp_path, options[0][1])
    assert (
        audited["source_digests"]["dataset/Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv"]
        == hashlib.sha256(first.read_bytes()).hexdigest()
    )
    assert {path.name: path.read_bytes() for path in cache.iterdir() if path.is_file()} == before


def test_conflicting_rows_are_rejected(tmp_path):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    path = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            "test,separate_files,Original,original_only,0.0,[],Full Features,RF,"
            "Default Hyperparameters,1,split,100,0.95,0.9\n"
        )
    with pytest.raises(ArtifactError, match="Ambiguous duplicate"):
        load_source(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")


def test_selected_source_cannot_escape_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    path = outside / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(path)
    root = tmp_path / "root"
    root.mkdir()
    (root / "Cache_Results").symlink_to(outside, target_is_directory=True)
    for relative in (
        "../outside/CACHE_A-Stacking_Classifiers_Results_Run_1.csv",
        str(path),
        "Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv",
    ):
        with pytest.raises(ArtifactError):
            load_source(root, relative)


@pytest.mark.parametrize("loader", [load_source, load_source_with_audit])
def test_concurrent_family_replacement_is_rejected(tmp_path, monkeypatch, loader):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    first = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    second = cache / "CACHE_A-Stacking_Classifiers_Results_Run_2.csv"
    _cache(first)
    _cache(second, run=2)
    original = methodology_source.read_bytes
    changed = False

    def concurrent_read(root, relative):
        nonlocal changed
        content = original(root, relative)
        if not changed and relative.endswith("Run_1.csv"):
            changed = True
            replacement = cache / "replacement.tmp"
            _cache(replacement, run=2, score="0.99")
            replacement.replace(second)
        return content

    monkeypatch.setattr(methodology_source, "read_bytes", concurrent_read)
    with pytest.raises(ArtifactError, match="changed during reading"):
        loader(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")


def test_missing_attack_scope_is_not_invented(tmp_path):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    path = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(path, attack="")
    with pytest.raises(ArtifactError, match="lacks attack scope"):
        load_source(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")


def test_audit_keeps_valid_run_but_excludes_conflict_and_malformed_file(tmp_path):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    first = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    second = cache / "CACHE_A-Stacking_Classifiers_Results_Run_2.csv"
    third = cache / "CACHE_A-Stacking_Classifiers_Results_Run_3.csv"
    _cache(first)
    with first.open("a", encoding="utf-8") as stream:
        stream.write(
            "test,separate_files,Original,original_only,0.0,[],Full Features,RF,"
            "Default Hyperparameters,1,split,100,0.95,0.9\n"
        )
    _cache(second, run=2)
    third.write_text("broken,header\nonly-one-value\n")
    result = load_source_with_audit(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")
    assert [row["experiment_run"] for row in result["rows"]] == [2]
    assert len(result["audit"]) == 3
    assert sum("Ambiguous duplicate" in item["reason"] for item in result["audit"]) == 2
    assert any("Invalid cache CSV" in item["reason"] for item in result["audit"])


def test_verified_export_is_offered_before_cache():
    artifacts = [
        SimpleNamespace(
            producer="stacking",
            kind="csv",
            path="D/Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv",
        ),
        SimpleNamespace(producer="stacking", kind="csv", path="D/Stacking/Statistics/Within_Runs/Observations.csv"),
    ]
    assert [option[2] for option in source_options(artifacts)] == ["export", "cache"]


@pytest.mark.parametrize("nested", [False, True])
def test_verified_export_reports_newer_cache_as_potentially_stale(tmp_path, nested):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    primary = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(primary)
    row = load_source(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")[0]
    statistics = tmp_path / "Stacking" / "Statistics"
    report = statistics / "Within_Runs" / "Observations.csv" if nested else statistics / "Observations.csv"
    report.parent.mkdir(parents=True)
    with report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    manifest = statistics / "Manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["status", "snapshot_started_utc", "file", "sha256", "rows"])
        writer.writeheader()
        writer.writerow(
            dict(
                status="complete",
                snapshot_started_utc="2026-12-10T00:00:00Z",
                file="Within_Runs/Observations.csv" if nested else "Observations.csv",
                sha256=digest,
                rows=1,
            )
        )
    later = report.stat().st_mtime_ns + 1_000_000_000
    os.utime(primary, ns=(later, later))
    relative = "Stacking/Statistics/Within_Runs/Observations.csv" if nested else "Stacking/Statistics/Observations.csv"
    result = load_source_with_audit(tmp_path, relative)
    assert len(result["rows"]) == 1
    assert result["source_digests"][relative] == digest
    assert result["audit"][0]["severity"] == "warning"
    assert "Potentially stale" in result["audit"][0]["reason"]
    assert len(load_source(tmp_path, relative)) == 1


def _assert_cache_populations_share_a_canonical_file(tmp_path, status):
    import json

    cache = tmp_path / "dataset" / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    path = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(path)
    with path.open(newline="") as stream:
        original = next(csv.DictReader(stream))
    records = []
    for population in ("a", "b"):
        proof = {
            "version": 1,
            "status": status,
            "identity": "fixture",
            ("scope" if status == "migrated" else "context"): {
                "original": ["source"],
                "synthetic": [population],
                "seed": 42,
            },
        }
        if status == "migrated":
            from utils.stacking.cache_migration import migrate_row
            from utils.stacking.canonical_cache import metadata

            config = {"stacking": {"_synthetic_identity": {"original": ["source", population]}}}
            migrated, decision = migrate_row(original, config)
            assert decision == "migratable"
            proof = metadata(migrated)
        records.append({**original, "cache_provenance": json.dumps(proof)})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    before = path.read_bytes()
    options = source_options(discover(tmp_path).artifacts)
    result = load_source_with_audit(tmp_path, options[0][1])
    assert len(result["rows"]) == 2
    assert not result["audit"]
    assert path.read_bytes() == before


def test_cache_populations_share_a_canonical_file_without_collapsing(tmp_path):
    _assert_cache_populations_share_a_canonical_file(tmp_path, "verified")


def test_migrated_cache_populations_share_a_canonical_file_without_collapsing(tmp_path):
    _assert_cache_populations_share_a_canonical_file(tmp_path, "migrated")
