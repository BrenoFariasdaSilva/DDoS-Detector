"""Regression tests for dashboard discovery and artifact boundaries."""

import zipfile

import pytest

from Dashboards.analytics import (
    export_csv,
    finite_number,
    summarize,
)
from Dashboards.audit import audit_archive
from Dashboards.catalog import classify, discover
from Dashboards.readers import (
    ArtifactError,
    json_records,
    parse_artifact_table,
    parse_table,
    read_table,
    read_bytes,
    safe_path,
)


@pytest.mark.parametrize(
    ("path", "producer"),
    [
        ("D/01/Stacking/Cache_Results/a.csv", "stacking"),
        ("D/01/Feature_Analysis/Genetic_Algorithm/a.csv", "ga"),
        ("D/01/Feature_Analysis/PCA/a.csv", "pca"),
        ("D/01/Feature_Analysis/RFE/a.csv", "rfe"),
        ("D/01/Feature_Analysis/Extra_Trees/a.csv", "extra_trees"),
        ("D/01/Hyperparameter_Optimization/a.csv", "hpo"),
        ("D/01/Converted/data.csv", "converter"),
        ("D/01/Dataset_Description/report.csv", "descriptor"),
        ("D/01/Data_Separability/plot.png", "descriptor"),
        ("D/01/Data_Augmentation/data_augmentation_results.csv", "wgangp"),
    ],
)
def test_producer_discovery(path, producer):
    classified = classify(path)
    assert classified is not None
    assert classified[0] == producer


@pytest.mark.parametrize(
    "path",
    [
        "../Stacking/results.csv",
        "/Stacking/results.csv",
        "D/Stacking/model.pkl",
        "D/Data_Augmentation/Samples/large.csv",
        "D/Data_Augmentation/Checkpoints/model.pt",
        "D/raw.csv",
        "D/Stacking/Cache_Results/results.csv.bak",
    ],
)
def test_unsupported_artifacts_are_excluded(path):
    assert classify(path) is None


def test_dataset_scope():
    result = classify("CICDDoS2019/01-12/Feature_Analysis/Stacking/results.csv")
    assert result == ("stacking", "CICDDoS2019/01-12", "csv")


def test_csv_rows():
    table = parse_table(b"metric,value\nF1,0.91\n")
    assert table.columns == ("metric", "value")
    assert table.rows == (("F1", "0.91"),)
    assert not table.truncated


def test_csv_truncation():
    table = parse_table(b"a\n1\n2\n3\n", max_rows=2)
    assert len(table.rows) == 2
    assert table.truncated


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"a,a\n1,2\n",
        b"a,b\n1\n",
        b"a,\n1,2\n",
    ],
)
def test_invalid_csv(content):
    with pytest.raises(ArtifactError):
        parse_table(content)


def test_numeric_summary():
    result = summarize(["1", "3", "", "nan", "inf"])

    assert result["valid"] == 2
    assert result["missing"] == 3
    assert result["mean"] == 2
    assert result["std"] == pytest.approx(2**0.5)


def test_missing_not_zero():
    result = summarize(["", None, "nan"])
    assert result["mean"] is None
    assert result["valid"] == 0
    assert finite_number("0") == 0
    assert finite_number(True) is None


def test_single_observation():
    assert summarize([0.9])["std"] is None


def test_spreadsheet_export():
    output = export_csv(["model"], [["=1+1"]])
    assert b"'=1+1" in output


def test_json_histories():
    assert json_records({"epoch": [1, 2], "loss": [5, 3]}) == [
        {"epoch": 1, "loss": 5},
        {"epoch": 2, "loss": 3},
    ]


def test_incompatible_json_arrays():
    assert json_records({"a": [1, 2], "b": [1]}) == []


def test_traversal(tmp_path):
    with pytest.raises(ArtifactError):
        safe_path(tmp_path, "../outside.csv")


def test_symbolic_link(tmp_path):
    target = tmp_path / "target.csv"
    target.write_text("a\n1\n", encoding="utf-8")
    link = tmp_path / "link.csv"
    link.symlink_to(target)

    with pytest.raises(ArtifactError):
        safe_path(tmp_path, "link.csv")


def test_read_limit(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_bytes(b"123456789")

    with pytest.raises(ArtifactError):
        read_bytes(tmp_path, "sample.csv", max_bytes=3)


def test_read_only_inventory(tmp_path):
    directory = tmp_path / "Example" / "Stacking"
    directory.mkdir(parents=True)

    file = directory / "results.csv"
    original = b"accuracy\n0.9\n"
    file.write_bytes(original)

    before = file.stat().st_mtime_ns

    inventory = discover(tmp_path)

    assert len(inventory.artifacts) == 1
    assert file.read_bytes() == original
    assert file.stat().st_mtime_ns == before


def test_discovery_limit(tmp_path):
    directory = tmp_path / "Stacking"
    directory.mkdir()

    for index in range(3):
        (directory / f"{index}.csv").write_text("a\n1\n", encoding="utf-8")

    inventory = discover(tmp_path, max_files=1)
    assert inventory.truncated
    assert inventory.examined == 1


def test_archive_audit(tmp_path):
    from Dashboards.fixtures import create_fixtures

    path = tmp_path / "results.zip"
    create_fixtures(tmp_path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(
            tmp_path / "Example/Stacking/Cache_Results/Results_Run_1.csv",
            "CICDDoS2019/01-12/Stacking/Cache_Results/Results_Run_1.csv",
        )
        archive.writestr(
            "CICDDoS2019/01-12/Data_Augmentation/Samples/raw.csv",
            "raw\n1\n",
        )

    report = audit_archive(path)

    assert report["recognized_artifacts"] == {"stacking": 1}
    assert report["validated_csv_samples"] == {"stacking": 1}
    assert not report["errors"]


TOP_FEATURES_PATH = "CICDDoS2019/01-12/Stacking/Datasets_CICDDoS2019_01_12_top_features_Run_1.csv"


def test_stacking_unnamed_feature_index():
    content = b",RandomForestClassifier,LSTM,total\nFlow Duration,4,3,7\nTotal Fwd Packets,3,2,5\n"

    table = parse_artifact_table(content, TOP_FEATURES_PATH)

    assert table.columns == (
        "feature_name",
        "RandomForestClassifier",
        "LSTM",
        "total",
    )

    assert table.rows == (
        ("Flow Duration", "4", "3", "7"),
        ("Total Fwd Packets", "3", "2", "5"),
    )

    assert not table.truncated


def test_empty_stacking_feature_report():
    table = parse_artifact_table(
        b'""\n',
        TOP_FEATURES_PATH,
    )

    assert table.columns == ("feature_name",)
    assert table.rows == ()


def test_named_feature_index_remains_unchanged():
    table = parse_artifact_table(
        b"feature_name,RF,total\nDuration,2,2\n",
        TOP_FEATURES_PATH,
    )

    assert table.columns == ("feature_name", "RF", "total")


def test_ordinary_csv_still_rejects_unnamed_columns():
    with pytest.raises(ArtifactError):
        parse_artifact_table(
            b",RF,total\nDuration,2,2\n",
            "Example/Stacking/results.csv",
        )


@pytest.mark.parametrize(
    "content",
    [
        b",RF,,total\nDuration,2,3,5\n",
        b",RF,RF,total\nDuration,2,3,5\n",
        b",RF\nDuration,2\n",
        b",feature_name,total\nDuration,2,2\n",
        b",RF,total\nDuration,2\n",
        b'""\nDuration\n',
    ],
)
def test_invalid_feature_report_still_rejected(content):
    with pytest.raises(ArtifactError):
        parse_artifact_table(content, TOP_FEATURES_PATH)


def test_feature_report_filesystem_reader_is_read_only(tmp_path):
    path = tmp_path / TOP_FEATURES_PATH
    path.parent.mkdir(parents=True)

    original = b",RF,total\nFlow Duration,2,2\n"
    path.write_bytes(original)

    before = path.stat().st_mtime_ns

    table = read_table(tmp_path, TOP_FEATURES_PATH)

    assert table.columns == ("feature_name", "RF", "total")
    assert path.read_bytes() == original
    assert path.stat().st_mtime_ns == before


def test_archive_audit_accepts_indexed_feature_report(tmp_path):
    path = tmp_path / "results.zip"

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            TOP_FEATURES_PATH,
            ",RF,total\nFlow Duration,2,2\n",
        )

    report = audit_archive(path)

    assert report["recognized_artifacts"] == {"stacking": 1}
    assert report["validated_csv_samples"] == {"stacking": 1}
    assert not report["errors"]
