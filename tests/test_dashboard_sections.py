"""Regression coverage for dashboard navigation and artifact discovery."""

import pytest

from results_dashboard.catalog import Artifact, classify
from results_dashboard.sections import artifact_section


@pytest.mark.parametrize(
    ("directory", "expected"),
    [
        ("Within_Runs", "Within-run results and classifier rankings"),
        ("Across_Runs", "Across-run statistics and reproducibility"),
        ("Augmentation", "Original versus augmented training"),
        ("Augmentation_Ratios", "Augmentation ratio comparisons"),
        ("Hyperparameters", "Default versus optimized hyperparameters"),
        ("Feature_Selection", "Feature selection comparisons"),
        ("Classifiers", "Matched classifier comparisons"),
        ("Coverage", "Experiment coverage and provenance"),
    ],
)
def test_stacking_statistics_sections(directory, expected):
    path = f"D/01-12/Feature_Analysis/Stacking/Statistics/{directory}/data.csv"

    result = classify(path)
    assert result is not None

    producer, dataset, kind = result

    artifact = Artifact(path, producer, dataset, kind, 100, 0)

    assert artifact_section(artifact) == expected


@pytest.mark.parametrize(
    "directory",
    ["Checkpoints", "Samples"],
)
@pytest.mark.parametrize(
    "filename",
    [
        "example_metrics_history.json",
        "example.quality.json",
        "example.provenance.json",
        "example.timing.json",
    ],
)
def test_wgangp_metadata_is_visible(directory, filename):
    result = classify(f"D/01-12/Data_Augmentation/{directory}/{filename}")

    assert result == ("wgangp", "D/01-12", "json")


@pytest.mark.parametrize(
    "filename",
    ["model.pt", "model.pth", "data_augmented.csv"],
)
def test_wgangp_large_artifacts_are_excluded(filename):
    assert classify(f"D/01-12/Data_Augmentation/Samples/{filename}") is None


@pytest.mark.parametrize(
    "path",
    [
        "__MACOSX/D/Stacking/results.csv",
        "D/Stacking/._results.csv",
        "D/.hidden/Stacking/results.csv",
    ],
)
def test_archive_metadata_is_excluded(path):
    assert classify(path) is None
