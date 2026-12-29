"""Audit recovery from isolated, identity-bound Stacking bundles."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from utils.ablation.matrices import derive, enrich, metric_audit
from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact, Limits, decode


def fixture(**changes):
    row = dict(
        model_name="Tree",
        experiment_id="abc",
        experiment_run=1,
        n_samples_test=4,
        n_samples_train=16,
        dataset="flows",
        execution_mode="separate_files",
        attack_types_combined=None,
        feature_set="Full Features",
        classifier_type="Individual",
        model="DecisionTreeClassifier",
        hyperparameter_mode="Default Hyperparameters",
        experiment_mode="original_only",
        augmentation_ratio=0.0,
        data_augmentation_enabled=False,
        n_features=2,
        cv_method="StratifiedKFold(n_splits=10)",
        hyperparameters={"max_depth": 3},
        features_list=["f1", "f2"],
    )
    experiment = dict(row)
    row.update(
        data_source="Original",
        classes='["a","b"]',
        accuracy=0.75,
        seed=42,
    )
    row.update(changes)
    results, audit = reconcile([Artifact("site", "results.csv", "consolidated", "result", ((1, row),))])
    assert not audit
    bundle = {
        "artifact_identity": {"result": row, "directory_name": "run"},
        "experiment": experiment,
        "metrics": {"accuracy": 0.75},
        "configuration": {"evaluation": {"random_state": 42}},
        "class_labels_file": "class_label_mapping.json",
    }
    mapping = {
        "confusion_matrix_order": ["a", "b"],
        "classification_report_order": ["a", "b"],
        "encoded_to_class": [{"class_label": "a", "encoded_label": 0}, {"class_label": "b", "encoded_label": 1}],
    }

    def artifact(name, content):
        return decode("site", Path("run") / name, content, Limits())

    return results, [
        artifact("experiment_metrics_metadata.json", json.dumps(bundle).encode()),
        artifact("class_label_mapping.json", json.dumps(mapping).encode()),
        artifact("confusion_matrix_raw.csv", b"true_label,a,b\na,2,1\nb,0,1\n"),
    ]


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ([[3, 0], [1, 0]], (3 / 4, 1 / 2, 9 / 16, 3 / 4, 9 / 14, 3 / 8, 1 / 2, 3 / 7, 0, 1, 6 / 7, 0)),
        ([[1, 2], [0, 1]], (1 / 2, 2 / 3, 5 / 6, 1 / 2, 1 / 2, 2 / 3, 2 / 3, 1 / 2, 2 / 3, 0, 1 / 2, 1 / 2)),
        (
            [[1, 2, 0], [3, 1, 0], [1, 2, 4]],
            (
                3 / 7,
                97 / 252,
                3 / 5,
                3 / 7,
                2665 / 5544,
                7 / 15,
                97 / 252,
                475 / 1188,
                74 / 385,
                4 / 7,
                1 / 4,
                2 / 9,
                8 / 11,
            ),
        ),
        (
            [[4, 0, 0], [1, 3, 0], [1, 2, 0]],
            (7 / 11, 7 / 12, 76 / 165, 7 / 11, 8 / 15, 19 / 45, 7 / 12, 22 / 45, 16 / 77, 4 / 11, 4 / 5, 2 / 3, 0),
        ),
    ],
)
def test_reference_values_without_training_dependencies(data, expected):
    """Use exact fractions from the independent full-stack parity cases, including undefined precision."""
    labels = [str(i) for i in range(len(data))]
    records = tuple(
        (i + 2, dict(true_label=label, **dict(zip(labels, counts, strict=True))))
        for i, (label, counts) in enumerate(zip(labels, data, strict=True))
    )
    scores = derive(Artifact("site", "confusion_matrix_raw.csv", "matrix", "raw", records), labels, sum(map(sum, data)))
    fields = (
        "accuracy",
        "balanced_accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
        "macro_precision",
        "macro_recall",
        "macro_f1_score",
        "fpr",
        "fnr",
    )
    actual = tuple(scores[k] for k in fields) + tuple(s["f1_score"] for s in scores["per_class_f1_scores"])
    assert actual == pytest.approx(expected)


def test_missing_counts_and_provenance_are_separate():
    results, evidence = fixture()
    original = results[0]
    enriched, issues = enrich(results, evidence)
    assert not issues
    assert original.row["macro_f1_score"] is None
    assert enriched[0].origins == original.origins
    assert enriched[0].row["accuracy"] == original.row["accuracy"]
    assert "accuracy" not in enriched[0].row["derived_metrics"]
    before, after = metric_audit([original, enriched[0]])
    assert before["missing_count"] == after["missing_count"] == after["remaining_count"] + after["derived_count"]
    assert after["missing_macro_f1_score"] == after["missing_per_class_f1_scores"] == 1
    assert "macro_f1_score" not in after["remaining_missing"]
    assert "training_time_s" in after["remaining_missing"]
    assert after["derived_values"]["fpr"] == pytest.approx(1 / 3)
    assert {item["sha256"] for item in after["evidence"]} == {a.digest for a in evidence}
    assert "zero_division=0" in after["method"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"accuracy": 0.5},
        {"zero_division": None},
        {"zero_division": 1},
        {"average": "micro"},
        {"metric_average": None},
        {"positive_label": "a"},
        {"metric_definitions": {"zero_division": 1}},
        {"metric_average": "unknown"},
        {"classes": '["b","a"]'},
        {"macro_f1_score": "bad"},
        {"per_class_f1_scores": [{"class_label": "a", "f1_score": 0.8}]},
        {"per_class_f1_scores": [{"class_label": "a", "f1_score": 0.8}, {"class_label": "a", "f1_score": 0.8}]},
    ],
)
def test_preserve_invalid_or_conflicting_measurements(overrides):
    results, evidence = fixture(**overrides)
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].status == "unverified_matrix"
    (audit,) = metric_audit(unchanged)
    assert audit["derived_count"] == 0 and audit["evidence"] == []
    if "per_class_f1_scores" in overrides:
        assert "per_class_f1_scores" in audit["invalid_metrics"]


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("metrics", "accuracy", 0.5),
        ("metrics", "per_class_f1_scores", "invalid"),
        ("experiment", "experiment_id", "foreign"),
        ("artifact_identity", "directory_name", "other"),
        ("configuration", "evaluation", {"random_state": 43}),
        ("configuration", "evaluation", {"average": "binary"}),
    ],
)
def test_cross_check_independent_metadata(section, field, value):
    results, evidence = fixture()
    evidence[0].records[0][1][section][field] = value
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].status == "unverified_matrix"


@pytest.mark.parametrize(
    "kind", ["absent", "duplicate", "normalized", "damaged", "wrong_dataset", "fraction", "negative", "zero_support"]
)
def test_reject_untrustworthy_counts(kind):
    results, evidence = fixture()
    matrix = evidence[-1]
    if kind == "absent":
        evidence.pop()
    elif kind == "duplicate":
        evidence.append(matrix)
    elif kind == "normalized":
        evidence[-1] = replace(matrix, kind="normalized_matrix")
    elif kind == "damaged":
        evidence[-1] = replace(matrix, errors=("truncated",))
    elif kind == "wrong_dataset":
        evidence[-1] = replace(matrix, dataset="another")
    elif kind == "zero_support":
        matrix.records[0][1]["a"] = "3"
        matrix.records[1][1]["b"] = "0"
    else:
        matrix.records[0][1]["a"] = "2.0" if kind == "fraction" else "-1"
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues


def test_competing_counts_cannot_win_by_traversal_order():
    results, evidence = fixture()
    _, alternate = fixture()
    alternate = [replace(a, source=f"nested/{a.source}") for a in alternate]
    alternate[-1].records[0][1].update(a="1", b="0")
    alternate[-1].records[1][1].update(a="1", b="2")
    for artifacts in (evidence + alternate, alternate + evidence):
        unchanged, issues = enrich(results, artifacts)
        assert unchanged == results and issues[0].reason == "Conflicting raw confusion evidence"


def test_unverified_derived_markers_and_invalid_scores_are_never_adopted():
    results, _ = fixture(derived_metrics=["accuracy"], _metric_evidence=[{"source": "fake"}], macro_f1_score="-1")
    (audit,) = metric_audit(results)
    assert audit["derived_metrics"] == audit["evidence"] == []
    assert audit["invalid_metrics"] == ["macro_f1_score"]


def test_cross_document_averaging_conflict():
    results, evidence = fixture(metric_average="weighted")
    evidence[0].records[0][1]["configuration"]["evaluation"]["average"] = "macro"
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].reason == "Conflicting averaging conventions"


def test_consistent_original_per_class_values_are_not_replaced():
    measured = [{"class_label": "a", "f1_score": 0.8}, {"class_label": "b", "f1_score": 2 / 3}]
    results, evidence = fixture(per_class_f1_scores=json.dumps(measured))
    updated, issues = enrich(results, evidence)
    assert not issues
    assert updated[0].row["per_class_f1_scores"] == measured
    (audit,) = metric_audit(updated)
    assert audit["missing_per_class_f1_scores"] == 0
    assert "per_class_f1_scores" not in audit["derived_values"]


def test_equivalent_copies_keep_all_recovery_digests():
    results, evidence = fixture()
    copy = [replace(item, source=f"copy/{item.source}") for item in evidence]
    updated, issues = enrich(results, evidence + copy)
    assert not issues
    (audit,) = metric_audit(updated)
    assert len(audit["evidence"]) == 6
    assert updated[0].origins == results[0].origins


def test_coverage_export_sources_and_precedence(tmp_path, monkeypatch):
    from utils.ablation.configuration import resolve
    from utils.ablation.runner import process
    from utils.ablation.reporting import _data

    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text("ablation:\n  sources:\n    confusion_matrices: false\n")
    _, bundle = fixture()
    raw = bundle[0].records[0][1]["artifact_identity"]["result"]
    records = [Artifact("site", "results.csv", "consolidated", "result", ((1, raw),)), *bundle]
    for flags, expected in [
        ([], False),
        (["--confusion-matrices"], True),
        (["--confusion-matrices", "--no-experiment-metadata"], False),
    ]:
        opts = resolve(["--coverage-only", *flags])
        report = process("site", records, opts)
        (audit,) = report.coverage["Metric_Audit"]
        assert audit["missing_macro_f1_score"] == audit["missing_per_class_f1_scores"] == 1
        assert bool(audit["derived_count"]) is expected
        (row,) = _data(report, opts)["Observations"]
        assert row["derived_metrics"] == audit["derived_metrics"]
        assert "macro_f1_score" not in raw
    with pytest.raises(SystemExit):
        resolve(["--confusion-matrices", "--no-confusion-matrices"])


def test_sparse_result_and_metadata_cannot_authorize_recovery():
    _, evidence = fixture()
    raw = {"experiment_id": "abc", "experiment_run": 1, "model_name": "Tree", "n_samples_test": 4}
    results, _ = reconcile([Artifact("site", "results.csv", "consolidated", "result", ((1, raw),))])
    doc = evidence[0].records[0][1]
    doc["artifact_identity"]["result"] = raw
    doc["experiment"] = dict(raw)
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].status == "unverified_matrix"


@pytest.mark.parametrize("layer", ["observation", "result", "experiment"])
@pytest.mark.parametrize(
    "field",
    [
        "features_list",
        "hyperparameters",
        "dataset",
        "cv_method",
        "data_augmentation_enabled",
        "n_samples_train",
        "attack_types_combined",
    ],
)
def test_all_three_identity_layers_must_be_complete(layer, field):
    results, evidence = fixture()
    meta = evidence[0].records[0][1]
    {"observation": results[0].row, "result": meta["artifact_identity"]["result"], "experiment": meta["experiment"]}[
        layer
    ].pop(field)
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].status == "unverified_matrix"


@pytest.mark.parametrize(
    "changes",
    [
        {"hyperparameters": {"max_depth": 5}},
        {"hyperparameters": {"max_depth": 3, "effective_training_configuration": {"other": True}}},
        {"features_list": ["f2", "f1"]},
        {"cv_method": "Other folds"},
    ],
)
def test_same_metrics_and_counts_do_not_prove_model_identity(changes):
    results, evidence = fixture()
    meta = evidence[0].records[0][1]
    meta["experiment"].update(changes)
    meta["artifact_identity"]["result"].update(changes)
    unchanged, issues = enrich(results, evidence)
    assert unchanged == results and issues[0].status == "unverified_matrix"


@pytest.mark.parametrize(
    "attacks,mode", [(None, "separate_files"), ([], "separate_files"), (["a", "b"], "combined_files")]
)
def test_producer_snapshot_matches_serialized_csv(attacks, mode):
    import csv
    import io

    _, evidence = fixture()
    meta = evidence[0].records[0][1]
    raw = meta["artifact_identity"]["result"]
    raw.pop("classes")
    raw.pop("seed")
    for section in (raw, meta["experiment"]):
        section.update(attack_types_combined=attacks, execution_mode=mode)
    raw["hyperparameters"] = json.dumps(raw["hyperparameters"])
    file = io.StringIO()
    writer = csv.DictWriter(file, fieldnames=list(raw))
    writer.writeheader()
    writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in raw.items()})
    source = decode("site", Path("results.csv"), file.getvalue().encode(), Limits())
    results, issues = reconcile([source])
    assert not issues
    enriched, issues = enrich(results, evidence)
    assert not issues and enriched[0].row["macro_f1_score"] == pytest.approx((0.8 + 2 / 3) / 2)
    (audit,) = metric_audit(enriched)
    assert not audit["invalid_metrics"] and audit["remaining_count"] == len(audit["remaining_missing"])


def test_malformed_or_missing_unlinked_bundle_cannot_override_verified_evidence():
    results, evidence = fixture()
    other = [replace(item, source=f"copy/{item.source}") for item in evidence]
    for incomplete in (other[:-1], other + [other[-1]], other[:2] + [replace(other[-1], errors=("truncated",))]):
        updated, issues = enrich(results, incomplete + evidence)
        assert issues and updated[0].row["macro_f1_score"] == pytest.approx((0.8 + 2 / 3) / 2)
        assert len(metric_audit(updated)[0]["evidence"]) == 3
