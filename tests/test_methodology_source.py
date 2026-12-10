"""Read-only methodology source contracts."""

import csv
from pathlib import Path

import pytest

from Dashboards.catalog import discover
from Dashboards.readers import ArtifactError
from Dashboards.research.methodology_source import load_source, source_options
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


def test_concurrent_family_replacement_is_rejected(tmp_path, monkeypatch):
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
        load_source(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")


def test_missing_attack_scope_is_not_invented(tmp_path):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    path = cache / "CACHE_A-Stacking_Classifiers_Results_Run_1.csv"
    _cache(path, attack="")
    with pytest.raises(ArtifactError, match="lacks attack scope"):
        load_source(tmp_path, "Stacking/Cache_Results/CACHE_A-Stacking_Classifiers_Results_Run_1.csv")
