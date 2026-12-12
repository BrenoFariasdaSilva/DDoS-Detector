"""Exact source differences are counted without merging observations."""

import csv
import hashlib

import pytest

from Dashboards.readers import ArtifactError
from Dashboards.research.methodology_discrepancy import load_discrepancy, reconcile_rows
from Dashboards.research.methodology_source import load_source_with_audit
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION

BASE = "D/Stacking"
REPORT = f"{BASE}/Statistics/Within_Runs/Observations.csv"
CACHE = f"{BASE}/Cache_Results/F-Stacking_Classifiers_Results_Run_1.csv"


def _cache(path, *, score, append=False):
    row = dict(
        dataset="test",
        execution_mode="separate_files",
        data_source="Original",
        experiment_mode="original_only",
        augmentation_ratio="0.0",
        attack_types_combined="[]",
        feature_set="Full Features",
        model_name="RF",
        hyperparameter_mode="Default Hyperparameters",
        experiment_run="1",
        cv_method="split",
        n_samples_test="100",
        weighted_f1_score=score,
        accuracy="0.9",
        cache_schema_version=CACHE_SCHEMA_VERSION,
    )
    with path.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CACHE_COLUMNS)
        if not append:
            writer.writeheader()
        writer.writerow(row)


def _fixture(tmp_path, *, score="0.8"):
    cache = tmp_path / CACHE
    cache.parent.mkdir(parents=True)
    _cache(cache, score=score)
    row = load_source_with_audit(tmp_path, CACHE)["rows"][0]
    report = tmp_path / REPORT
    report.parent.mkdir(parents=True)
    with report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    manifest = report.parent.parent / "Manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["status", "snapshot_started_utc", "file", "sha256", "rows"])
        writer.writeheader()
        writer.writerow(
            dict(
                status="complete",
                snapshot_started_utc="2026-12-10T00:00:00Z",
                file="Within_Runs/Observations.csv",
                sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                rows=1,
            )
        )
    return cache, report


def test_verified_report_and_cache_match_without_mutation(tmp_path):
    cache, report = _fixture(tmp_path)
    before = (cache.read_bytes(), report.read_bytes())
    result = load_discrepancy(tmp_path, REPORT, CACHE)
    assert result["counts"] == {"exact_match": 1}
    assert result["export_scope_rows"] == result["cache_scope_rows"] == 1
    assert (cache.read_bytes(), report.read_bytes()) == before


def test_native_field_change_and_cache_only_are_explicit(tmp_path):
    _fixture(tmp_path)
    exported = load_source_with_audit(tmp_path, REPORT)["rows"]
    active = load_source_with_audit(tmp_path, CACHE)["rows"]
    active[0]["weighted_f1_score"] = "0.80000000000001"
    extra = dict(active[0], experiment_run=2)
    result = reconcile_rows(exported, [*active, extra], report_path=REPORT, cache_path=CACHE)
    assert result["counts"] == {"changed_fields": 1, "cache_only": 1}
    assert result["rows"][0]["changed_fields"] == '["weighted_f1_score"]'
    assert result["export_scope_rows"] == 1 and result["cache_scope_rows"] == 2


def test_missing_field_differs_from_present_empty_field(tmp_path):
    _fixture(tmp_path)
    exported = load_source_with_audit(tmp_path, REPORT)["rows"]
    active = load_source_with_audit(tmp_path, CACHE)["rows"]
    exported[0]["optional_metadata"] = ""
    result = reconcile_rows(exported, active, report_path=REPORT, cache_path=CACHE)
    assert result["counts"] == {"changed_fields": 1}
    assert result["rows"][0]["changed_fields"] == '["optional_metadata"]'


def test_export_only_and_invalid_manifest(tmp_path):
    cache, report = _fixture(tmp_path)
    exported = load_source_with_audit(tmp_path, REPORT)["rows"]
    result = reconcile_rows(exported, [], report_path=REPORT, cache_path=CACHE)
    assert result["counts"] == {"export_only": 1}
    report.write_text("changed after manifest")
    with pytest.raises(ArtifactError, match="digest"):
        load_discrepancy(tmp_path, REPORT, CACHE)


def test_different_roots_are_not_compared(tmp_path):
    _fixture(tmp_path)
    with pytest.raises(ArtifactError, match="different result roots"):
        load_discrepancy(tmp_path, REPORT, "Other/Stacking/Cache_Results/F-Stacking_Classifiers_Results_Run_1.csv")


def test_ambiguous_cache_rows_remain_in_audit_not_exact_counts(tmp_path):
    cache, _ = _fixture(tmp_path)
    _cache(cache, score="0.95", append=True)
    result = load_discrepancy(tmp_path, REPORT, CACHE)
    assert result["cache_scope_rows"] == 0
    assert result["counts"] == {"export_only": 1}
    assert len(result["cache_audit"]) == 2


def test_exact_budget_refuses_partial_discrepancy_counts(tmp_path, monkeypatch):
    import Dashboards.research.methodology_discrepancy as module

    _fixture(tmp_path)
    exported = load_source_with_audit(tmp_path, REPORT)["rows"]
    active = load_source_with_audit(tmp_path, CACHE)["rows"]
    active.append(dict(active[0], experiment_run=2))
    monkeypatch.setattr(module, "MAX_RECONCILIATION_ROWS", 1)
    with pytest.raises(ArtifactError, match="row budget"):
        reconcile_rows(exported, active, report_path=REPORT, cache_path=CACHE)
