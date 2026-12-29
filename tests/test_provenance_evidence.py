"""Prove that optional evidence reflects actual stacking events."""

from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import stacking
import utils
from utils import provenance
from utils.stacking import cache_storage


@pytest.fixture
def evidence(monkeypatch):
    """Observe only the recorder boundary and prevent external notifications."""
    observer = Mock()
    observer.enabled.return_value = True
    monkeypatch.setattr(utils, "provenance", observer, raising=False)
    monkeypatch.setattr(stacking, "send_exception_via_telegram", Mock())
    monkeypatch.setattr(stacking, "send_telegram_message", Mock())
    return observer


@pytest.mark.parametrize("chunked", [True, False])
def test_exact_split_and_feature_order(evidence, chunked):
    """Compare the recorded split to the independent deterministic index split."""
    frame = pd.DataFrame({"x": range(20), "notes": ["A"] * 20, "b": range(20, 40), "target": ["a", "b"] * 10})
    config = stacking.get_default_config()
    config["evaluation"]["random_state"] = 17

    def split():
        if chunked:
            return stacking.prepare_evaluation_data_splits(frame, config)
        return stacking.scale_and_split(frame.drop(columns="target"), frame["target"], config=config)

    observed = split()
    expected = train_test_split(np.arange(20), random_state=17, test_size=0.2, stratify=frame["target"])
    evidence.record_features.assert_called_once_with(["x", "b"])
    evidence.record_split.assert_called_once()
    assert evidence.record_split.call_args.kwargs == {"seed": 17}
    for actual, reference in zip(evidence.record_split.call_args.args, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    evidence.reset_mock()
    evidence.enabled.return_value = False
    disabled = split()
    evidence.record_split.assert_not_called()
    evidence.record_features.assert_not_called()
    for actual, reference in zip(observed[:4], disabled[:4], strict=True):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("load", [stacking.load_dataset, stacking.load_augmented_dataset])
def test_record_only_loaded_inputs(load, evidence, tmp_path):
    """Ignore missing files and skip evidence reads when disabled."""
    source = str(tmp_path / "signals.csv")
    config = stacking.get_default_config()
    assert load(source, config=config) is None
    evidence.record_input.assert_not_called()
    pd.DataFrame({"x": [2, 1], "target": [0, 1]}).to_csv(source, index=False)
    evidence.enabled.return_value = False
    assert load(source, config=config) is not None
    evidence.record_input.assert_not_called()
    evidence.enabled.return_value = True
    assert load(source, config=config) is not None
    evidence.record_input.assert_called_once_with(source)
    evidence.record_cache_hit.assert_not_called()


def test_record_only_committed_final_output(evidence, tmp_path):
    """Never report staged, failed or rolled back snapshots as published."""
    runtime = Mock()
    runtime.get_cache_backup_path.return_value = str(tmp_path / "backup.csv")
    runtime.os.path.isfile.return_value = False
    destination = str(tmp_path / "result.csv")

    def publish():
        cache_storage.persist_final_results_dataframe_atomically(destination, Mock(), None, None, {}, _runtime=runtime)

    runtime.replace_cache_file_atomically.side_effect = [None, OSError("failed primary publication")]
    with pytest.raises(OSError, match="failed primary"):
        publish()
    evidence.record_output.assert_not_called()
    runtime.replace_cache_file_atomically.side_effect = None
    evidence.enabled.return_value = False
    publish()
    evidence.record_output.assert_not_called()
    evidence.enabled.return_value = True
    publish()
    evidence.record_output.assert_called_once_with(destination)


def test_recovery_counts_only_accepted_rows(evidence, monkeypatch):
    """A matching key alone is insufficient when feature order changed."""
    from utils.stacking import classifier_execution

    runtime = Mock()
    runtime.build_resume_cache_key.return_value = "key"
    runtime.build_cached_telegram_result_messages.return_value = ("saved", "saved")
    monkeypatch.setattr(classifier_execution.run_eta, "snapshot", Mock())
    monkeypatch.setattr(classifier_execution.run_eta, "fields", Mock(return_value=""))
    results: dict = {}

    def recover(names):
        return classifier_execution.recover_cached_individual_classifier_result(
            {"key": {"features_list": names}},
            "separate_files",
            "Original",
            "original_only",
            None,
            None,
            "Full Features",
            "Decision Tree",
            results,
            1,
            1,
            Mock(),
            expected_feature_names=["a", "b"],
            _runtime=runtime,
        )

    assert recover(["b", "a"]) == (False, 1)
    evidence.record_cache_hit.assert_not_called()
    assert recover(["a", "b"]) == (True, 2)
    evidence.record_cache_hit.assert_called_once_with()
    assert results["Full Features", "Decision Tree"]["features_list"] == ["a", "b"]


def test_run_reconciliation_excludes_fresh_commits(evidence, monkeypatch):
    """Selected runs may contain both saved and newly evaluated configurations."""
    from utils.stacking import run_dispatch

    monkeypatch.setattr(run_dispatch, "current_outcomes", Mock())
    scope = Mock()
    scope.grids = {1: Mock()}
    scope.grids[1].selection.plan = ["a", "b", "c"]
    scope.blocked = {}
    scope.committed = {1: {"a"}}
    scope._matches.return_value = [{}, {}, {}]
    counts, _ = run_dispatch.Scope._verify_outcome(scope, 1)
    assert counts["recovered"] == 2
    evidence.record_cache_hit.assert_called_once_with(count=2)


def test_committed_producer_receipts(evidence, tmp_path):
    """Observe only published artifacts and avoid rehashing large model bundles."""
    from utils import dashboard_metadata, oom_artifact, synthetic_dashboard

    output = tmp_path / "samples.csv"
    output.write_text("x,target\n1,0\n")
    with (
        patch.object(provenance, "enabled", return_value=True),
        patch.object(provenance, "record_digest") as digest,
    ):
        oom_artifact.publish_completion(output, "fixture")
        digest.assert_called_once_with("output", oom_artifact.file_sha256(output), size=output.stat().st_size)
    assert oom_artifact.completed_matches(output, "fixture")
    metadata = tmp_path / "generation_history.json"
    assert dashboard_metadata.publish_metadata(metadata, {"history_data": {}})
    evidence.record_output.assert_called_with(metadata)
    companion = output.with_suffix(".provenance.json")
    companion.write_text("{}")
    synthetic_dashboard.publish_quality(output, None)
    evidence.record_output.assert_called_with(companion)
    evidence.reset_mock()
    evidence.enabled.return_value = False
    oom_artifact.publish_completion(output, "fixture")
    assert dashboard_metadata.publish_metadata(metadata, {"history_data": {}})
    synthetic_dashboard.publish_quality(output, None)
    evidence.record_output.assert_not_called()


def test_tuning_reuses_membership_and_records_warm_trials(evidence, tmp_path):
    """Preserve the same study on replay and capture only accepted trial reuse."""
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier

    from utils.hpo_features import prepare_dataset, resolve_representation
    from utils.hpo_search import run_search

    source = tmp_path / "study.csv"
    pd.DataFrame({"sensor": np.arange(100), "Label": [0, 1] * 50}).to_csv(source, index=False)
    dataset = prepare_dataset(source)
    representation = resolve_representation(dataset, "full")
    output = tmp_path / "results.csv"

    def search():
        return run_search(
            dataset,
            representation,
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
            [{"max_depth": 1}],
            lambda model, y, pred, x: {"f1_score": f1_score(y, pred, average="weighted")},
            tmp_path / "cache",
            tmp_path / "exports",
            output,
            "fixture",
            skip_existing=True,
            progress=lambda message: None,
        )

    first = search()
    evidence.record_hpo.assert_called_once_with(dataset.identity, first["experiment_id"])
    evidence.record_cache_hit.assert_not_called()
    evidence.record_output.assert_called_with(output)
    replay = search()
    assert replay["experiment_id"] == first["experiment_id"]
    evidence.record_cache_hit.assert_called_once_with(count=1)
