"""Check inference eligibility, descriptive direction and raw-count enrichment."""

import pytest

from utils.ablation.matrices import derive, enrich
from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact
from utils.ablation.statistics import Policy, describe, infer
from utils.augmentation_ablation import holm


def test_source_level_inference() -> None:
    """Repeated observations must not inflate independent support."""
    groups = {
        "one": {"a": [0.5] * 100},
        "ties": {str(i): [0.0] for i in range(6)},
        "many": {str(i): [i / 10] * (20 if i == 1 else 1) for i in range(1, 7)},
    }
    policy = Policy(symmetric=True)
    report = infer(groups, policy)
    assert report == infer(groups, policy)
    assert "interval" not in report["one"]
    assert report["ties"]["status"] == "interval only"
    assert report["many"]["source_mean"] == pytest.approx(0.35)
    assert report["many"]["sign_p"] == 0.03125
    assert report["many"]["signed_rank_holm"] == 0.0625
    assert holm([0.2, 0.01, 0.05]) == pytest.approx([0.2, 0.03, 0.1])
    with pytest.raises(ValueError):
        Policy(minimum_sources=4)


def test_cost_direction_and_missing_spread() -> None:
    """Keep raw changes separate from improvement direction."""
    report = describe([(2, -1), (4, 0), (5, -2)], "training_time_s")
    assert report["Mean"] == -1 and report["improvement"] == 1
    assert report["wins"] == 2 and report["ties"] == 1
    assert describe([(1, 0.5)], "accuracy")["variance"] is None


def test_verified_matrix() -> None:
    """Verify held-out count, ordered labels, raw integers and exact experiment linkage."""
    counts = Artifact(
        "site",
        "bundle/confusion_matrix_raw.csv",
        "matrix",
        "hash",
        ((2, {"true_label": "a", "a": "2", "b": "1"}), (3, {"true_label": "b", "a": "0", "b": "1"})),
    )
    labels = ["a", "b"]
    metrics = derive(counts, labels, 4)
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1_score"] == pytest.approx((0.8 + 2 / 3) / 2)
    for order, total in ((labels, 3), (labels[::-1], 4)):
        with pytest.raises(ValueError):
            derive(counts, order, total)
    experiment = dict(
        model_name="custom",
        experiment_run=1,
        n_samples_test=4,
        experiment_id="x",
        dataset="flows",
        execution_mode="separate_files",
        attack_types_combined=None,
        feature_set="Full Features",
        classifier_type="Individual",
        model="Tree",
        hyperparameter_mode="Default Hyperparameters",
        experiment_mode="original_only",
        augmentation_ratio=0.0,
        data_augmentation_enabled=False,
        n_features=2,
        n_samples_train=16,
        cv_method="StratifiedKFold(n_splits=10)",
        hyperparameters={"max_depth": 3},
        features_list=["f1", "f2"],
    )
    row = dict(experiment, data_source="Original")
    results, _ = reconcile([Artifact("site", "results.csv", "consolidated", "results", ((1, row),))])
    meta = Artifact(
        "site",
        "bundle/experiment_metrics_metadata.json",
        "metadata",
        "m",
        ((1, {"artifact_identity": {"result": row, "directory_name": "bundle"}, "experiment": experiment}),),
    )
    mapping = Artifact(
        "site", "bundle/class_label_mapping.json", "metadata", "l", ((1, {"confusion_matrix_order": labels}),)
    )
    enriched, issues = enrich(results, [counts, meta, mapping])
    assert not issues and enriched[0].row["accuracy"] == 0.75
    assert results[0].row["accuracy"] is None
    for mismatch in ({"classes": ["cat", "dog"]}, {"attack_types_combined": '["cat","dog"]'}):
        row.update(mismatch)
        incompatible, _ = reconcile([Artifact("site", "results.csv", "consolidated", "results", ((1, row),))])
        unchanged, rejected = enrich(incompatible, [counts, meta, mapping])
        assert unchanged == incompatible and rejected[0].status == "unverified_matrix"
        row.pop(next(iter(mismatch)))
    row["attack_types_combined"] = None
    mapping.records[0][1]["encoded_to_class"] = [
        {"encoded_label": 0, "class_label": "b"},
        {"encoded_label": 1, "class_label": "a"},
    ]
    assert enrich(results, [counts, meta, mapping])[1][0].reason == "Conflicting encoded mapping"
    del mapping.records[0][1]["encoded_to_class"]
    row["experiment_id"] = "other"
    assert enrich(results, [counts, meta, mapping])[1][0].status == "unverified_matrix"


def test_relative_change_and_source_eligibility() -> None:
    """Do not divide by zero or promote metadata matches to independent evidence."""
    from utils.ablation.statistics import summarize

    raw = dict(model_name="custom", experiment_run=1, experiment_id="x", evaluation_population="real_validation")
    a, b = (
        reconcile([Artifact("site", "results.csv", "consolidated", "digest", ((1, dict(raw, accuracy=x)),))])[0][0]
        for x in [0, 0.5]
    )
    index = {"a": a, "b": b}
    edge = dict(
        reference="a",
        candidate="b",
        dataset="site",
        grade="B",
        factor="feature",
        before="full",
        after="subset",
        run=1,
        deltas={"accuracy": 0.5},
    )
    (summary,) = summarize([edge, edge], index, source_units={"site": "population"})
    assert summary["relative_count"] == 0 and summary["Sample Count"] == 1
    assert "interval" not in summary["inference"]
    edge.update(reference="b", candidate="a", deltas={"accuracy": -0.5})
    assert summarize([edge], index)[0]["mean_relative_percent"] == -100


def test_unequal_replication_and_complete_test_family() -> None:
    """Keep source weighting, zero exclusions and Holm family membership stable."""
    groups: dict[str, dict[str, list[float]]] = {
        "positive": {"a": [1, 3, 11], "b": [1], "c": [2], "d": [4], "e": [5]},
        "mixed": {"a": [-1], "b": [1], "c": [1], "d": [1], "e": [1]},
        "zero": {"a": [-1, 1], "b": [1], "c": [1], "d": [1], "e": [1]},
        "short": {"a": [1] * 20, "b": [], "c": [1]},
    }
    policy = Policy(iterations=500, seed=123)
    results = infer(groups, policy)
    assert results == infer(dict(reversed(list(groups.items()))), policy)
    assert results["positive"]["source_mean"] == 17 / 5
    # Five nonzero sources give 32 possible sign assignments under the null.
    assert results["positive"]["sign_p"] == 2 / 32
    assert results["positive"]["sign_holm"] == 4 / 32
    assert results["mixed"]["sign_p"] == results["mixed"]["sign_holm"] == 12 / 32
    assert results["zero"]["status"] == "interval only"
    assert "sign_p" not in results["zero"]
    assert results["short"] == {"source_count": 2, "status": "insufficient independent sources"}
