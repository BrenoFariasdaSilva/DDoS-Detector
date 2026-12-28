"""Verify deterministic measurement reconciliation without model execution."""

from dataclasses import replace

from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact


def sample(**changes) -> Artifact:
    """Construct one serialized cache observation with an arbitrary run number."""
    row = {
        "model_name": "custom",
        "model": "Estimator",
        "experiment_run": "41",
        "accuracy": "0.8",
        "f1_score": "0.75",
        "feature_set": "subset",
        "features_list": '["x"]',
        "attack_types_combined": '["z","y"]',
        "n_samples_test": "15",
        "hyperparameters": '{"n_jobs":4,"depth":3}',
        **changes,
    }
    return Artifact("A", "Cache-X_Results_Run_41.csv", "cache", "abc", ((2, row),))


def test_reconcile_preserves_metric_support_and_authority() -> None:
    """Retain cache authority, supplement missing scores and preserve both origins."""
    cache = sample(accuracy="0.8000000000000001", Hardware="A", per_class_f1_scores="")
    export = replace(
        sample(
            macro_f1_score="0.7",
            Hardware="B",
            training_time_s="15",
            attack_types_combined='["y","z"]',
            hyperparameters='{"depth":3,"n_jobs":1}',
        ),
        source="Combined_Results_Run_41.csv",
        kind="consolidated",
        digest="xyz",
    )
    results, audit = reconcile([export, cache])
    assert (results, audit) == reconcile([cache, export])
    assert len(results) == len(audit) == 1
    assert audit[0].status == "duplicate"
    assert [origin.digest for origin in results[0].origins] == ["abc", "xyz"]
    row = results[0].row
    assert row["weighted_f1_score"] == 0.75
    assert row["macro_f1_score"] == 0.7
    assert row["training_time_s"] is None
    assert row["per_class_f1_scores"] is None
    assert row["experiment_run"] == 41


def test_quarantine_and_context() -> None:
    """Contradictions cannot overwrite measurements or combine distinct test populations."""
    cache = sample()
    results, audit = reconcile([cache, sample(accuracy="0.3"), sample(experiment_run=2)])
    assert not results
    assert {entry.status for entry in audit} == {"conflict", "invalid"}
    results, audit = reconcile(
        [cache, sample(partition_identity="other"), sample(features_list='["y"]'), replace(cache, dataset="B")]
    )
    assert len(results) == 4
    assert not audit
    results, audit = reconcile([cache, replace(cache, source="Cache-Y_Results_Run_41.csv")])
    assert not results and audit[0].status == "ambiguous"


def test_auxiliary_artifacts_and_missing_runs() -> None:
    """Keep backups, feature ranks and aggregate reports out of the run population."""
    cache = sample()
    stage = replace(sample(experiment_run=None, run_index="best"), source="method.csv", kind="evaluation")
    ranking = replace(sample(run_index="ranked"), kind="evaluation")
    results, audit = reconcile([stage, ranking, replace(cache, kind="backup_cache"), replace(cache, kind="derived")])
    assert len(results) == 1 and results[0].row["experiment_run"] is None
    assert audit[0].status == "feature_evidence"


def test_timing_conflict_keeps_agreed_scores() -> None:
    """A timing discrepancy excludes the disputed cost while retaining predictive evidence."""
    rows, issues = reconcile([sample(elapsed_time_s=4), sample(elapsed_time_s=5)])
    assert issues[0].status == "conflict"
    assert rows[0].row["accuracy"] == 0.8
    assert rows[0].row["elapsed_time_s"] is None


def test_scientific_context_prevents_cross_population_enrichment() -> None:
    """Never borrow missing scores from differently encoded or partitioned observations."""
    for changes in ({"label_mapping": {"0": "b"}}, {"train_indices_sha256": "c"}, {"hyperparameters_enabled": True}):
        rows, audit = reconcile([sample(), sample(macro_f1_score=0.4, **changes)])
        assert len(rows) == 2 and not audit
        assert {item.row["macro_f1_score"] for item in rows} == {None, 0.4}
    rows, audit = reconcile([sample(hyperparameters_enabled=True, hyperparameter_mode="Default Hyperparameters")])
    assert not rows and audit[0].status == "invalid"


def test_weighted_stage_aliases_do_not_borrow_validation_scores() -> None:
    """Use the held-out weighted metric names emitted by the feature tools."""
    for tool in ("PCA", "RFE", "Genetic Algorithm", "Extra Trees", "unverified"):
        stage = sample(tool=tool, test_f1_score=0.6, test_precision=0.7, test_recall=0.8, cv_f1_score=0.95)
        results, _ = reconcile([replace(stage, kind="evaluation")])
        row = results[0].row
        metrics = row["weighted_f1_score"], row["weighted_precision"], row["weighted_recall"]
        assert metrics == ((0.6, 0.7, 0.8) if tool != "unverified" else (None, None, None))
