"""Training-only GA split, evaluation and artifact contracts on bounded fixtures."""

import pickle
import random
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import genetic_algorithm as ga
from utils import provenance, selection_evidence, selection_training


@pytest.fixture
def data(monkeypatch, tmp_path):
    config = ga.get_default_config()
    config["genetic_algorithm"]["export"]["results_dir"] = str(tmp_path)
    config["genetic_algorithm"]["multiprocessing"]["n_jobs"] = 1
    config["genetic_algorithm"]["cross_validation"]["n_folds"] = 2
    config["execution"].update(verbose=False)
    config["telegram"]["enabled"] = False
    config["dataset"]["target_column"] = "class"
    monkeypatch.setattr(ga, "CONFIG", config)
    for name in ("GA_STORE", "GA_FITNESS_ID", "GA_RUN_ID", "GA_CV_SPLITS", "GA_SELECTION"):
        monkeypatch.setattr(ga, name, None)
    for name in ("send_exception_via_telegram", "send_telegram_message", "set_runtime_process_name"):
        monkeypatch.setattr(ga, name, lambda *a, **kw: None)
    monkeypatch.setattr(ga, "generate_csv_and_image", lambda frame, path, **kw: frame.to_csv(path, index=False))
    frame = pd.DataFrame(
        {"class": ["one", "two"] * 20, "y": np.arange(40), "other": np.arange(40) % 3, "blind": np.zeros(40)}
    )
    train, test = train_test_split(np.arange(40), stratify=frame["class"], random_state=42, test_size=0.2)
    frame.loc[test, "blind"] = 2
    path = tmp_path / "input.csv"
    frame.to_csv(path, index=False)
    return frame, path, train, test


def test_ga_target_precedence(data, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["genetic_algorithm.py", "--target-column", "class"])
    cfg = ga.merge_configs(ga.get_default_config(), {"dataset": {"target_column": "other"}}, ga.parse_cli_args())
    assert cfg["dataset"]["target_column"] == "class"
    assert cfg["dataset"]["_target_source"] == "CLI"


def test_ga_freeze_recovery_and_holdout_perturbation(data):
    frame, path, train, test = data
    original = path.with_name("Genetic_Algorithm_Results.csv")
    original.write_text("historical\n")
    before = random.getstate(), pickle.dumps(np.random.get_state())
    first = ga.split_dataset(frame, str(path))
    assert first[4].tolist() == ["y", "other"]
    assert np.array_equal(first[0][:, 0], train)
    assert np.array_equal(first[1][:, 0], test)
    expected = selection_evidence.build("ga", path, "class", ["y", "other", "blind"], train, test, 42)
    assert ga.GA_SELECTION is not None
    assert all(ga.GA_SELECTION[k] == v for k, v in expected.items())
    assert ga.GA_SELECTION["validation_method"] == "StratifiedKFold(n_splits=2)"
    root = selection_evidence.training_directory(path.parent, path)
    (split,) = root.glob("*cache*.pkl")
    assert selection_evidence.matches(split, dict(expected, split_id=split.stem.split("_")[-1]))
    with patch.object(provenance, "record_cache_hit") as hit:
        second = ga.split_dataset(frame, str(path))
        hit.assert_called_once()
    assert before == (random.getstate(), pickle.dumps(np.random.get_state()))
    assert np.array_equal(first[0], second[0])
    frame.loc[test, "y"] = -10000
    frame.loc[test, "class"] = frame.loc[test, "class"].to_numpy()[::-1]
    frame.to_csv(path, index=False)
    with patch.object(selection_training, "train_test_split", return_value=(train, test)):
        changed = ga.split_dataset(frame, str(path))
    assert np.array_equal(first[0], changed[0])
    assert np.array_equal(first[2], changed[2])
    assert np.array_equal(first[4], changed[4])
    assert not np.array_equal(first[1], changed[1])
    assert original.read_text() == "historical\n"
    assert selection_evidence.matches(split, dict(expected, split_id=split.stem.split("_")[-1]))


def test_ga_fold_scaling_and_variance(data):
    X = np.array([[1.0, 0.0], [3.0, 0.0], [9.0, 2.0], [12.0, 8.0]])
    y = np.array([0, 1, 0, 1])
    folds = [(np.array([0, 1]), np.array([2, 3]))]
    with (
        patch.object(ga, "instantiate_estimator") as estimator,
        patch.object(ga, "safe_cv_predict", return_value=y[2:]) as predict,
    ):
        ga.run_cv_fold_loop(X, y, folds, None, 1)
    np.testing.assert_array_equal(estimator.return_value.fit.call_args.args[0], [[-1.0], [1.0]])
    np.testing.assert_array_equal(predict.call_args.args[1], [[7.0], [10.0]])


def test_ga_no_test_predictions_during_candidate_ranking(data):
    _, path, _, _ = data
    with (
        patch.object(ga, "load_cached_run_if_any", return_value=(None, None)),
        patch.object(ga, "execute_ga_setup_and_loop", return_value=([1, 0], 1, {})),
        patch.object(ga, "evaluate_feature_mask", return_value=(1.0,) * 6 + (0.0,) * 6 + (1,)),
        patch.object(ga, "evaluate_feature_mask_with_test", side_effect=AssertionError("early test access")),
        patch.object(ga, "finalize_iteration_progress"),
        patch.object(ga, "finalize_and_cache_iteration_result", return_value={}) as finish,
    ):
        ga.run_single_ga_iteration(
            np.ones((4, 2)),
            np.array([0, 1, 0, 1]),
            object(),
            object(),
            ["y", "other"],
            2,
            1,
            0.5,
            0.01,
            1,
            1,
            "input",
            str(path),
            2,
            None,
            {},
            2,
        )
        assert finish.call_args.args[2] == (1.0,) * 6
    low = {"metrics": [0.0, 0.0, 0.0, 0.1] + [1.0] * 9, "best_features": ["other"]}
    high = {"metrics": [0.0, 0.0, 0.0, 0.8] + [0.0] * 9, "best_features": ["y"]}
    _, winner, _, _ = ga.aggregate_sweep_results({2: {"runs": [low]}, 3: {"runs": [high]}}, 2, 3, "input")
    assert winner[0] == 3


def test_ga_winner_uses_saved_transform_and_actual_test_metrics(data):
    frame, path, _, _ = data
    X, test, y, labels, names, _ = ga.split_dataset(frame, str(path))
    with patch.object(ga, "evaluate_final_on_test", wraps=ga.evaluate_final_on_test) as score:
        ga.save_results(
            [1, 0],
            names,
            X,
            y,
            str(path),
            metrics=(0.9,) * 6 + (None,) * 6,
            X_test=test,
            y_test=labels,
            best_pop_size=2,
            n_generations=1,
            cxpb=0.5,
            mutpb=0.01,
        )
    assert score.call_count == 1
    root = selection_evidence.training_directory(path.parent, path)
    report = root / "Genetic_Algorithm_Results.csv"
    assert ga.GA_SELECTION is not None
    assert selection_evidence.matches(report, ga.GA_SELECTION)
    model, scaler, features, _ = ga.load_exported_artifacts(str(path))
    observed = score.call_args.args[1]
    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0))
    np.testing.assert_allclose(observed, scaler.transform(test)[:, :1])
    assert features == ["y"]
    expected = ga.evaluate_final_on_test(model, observed, labels)[0]
    row = pd.read_csv(report).iloc[0]
    assert row.test_f1_score == pytest.approx(expected[3])
    assert row.cv_f1_score == 0.9
    assert row.cv_method == "StratifiedKFold(n_splits=2)"
    with pytest.raises(ValueError, match="ordered predictors"):
        ga.prepare_test_data_for_loaded_model((X, test, y, labels, names), ["other", "y"], scaler)


def test_binary_target_keeps_positive_class_when_training_starts_positive(data):
    frame, path, train, test = data
    frame["class"] = (frame["class"] == frame["class"].iloc[train[0]]).astype(int)
    frame.to_csv(path, index=False)
    with patch.object(selection_training, "train_test_split", return_value=(train, test)):
        result = ga.split_dataset(frame, str(path))
    np.testing.assert_array_equal(result[2], frame["class"].iloc[train])
    np.testing.assert_array_equal(result[3], frame["class"].iloc[test])


def test_interrupted_ga_split_is_quarantined_before_recomputation(data):
    frame, path, _, _ = data
    with patch.object(selection_evidence, "publish", side_effect=MemoryError("before split receipt")):
        with pytest.raises(MemoryError, match="before split receipt"):
            ga.split_dataset(frame, str(path))
    root = selection_evidence.training_directory(path.parent, path)
    (split,) = root.glob("*cache*.pkl")
    assert not selection_evidence.receipt(split).exists()
    with patch.object(ga.pickle, "load", side_effect=AssertionError("unsealed split loaded")):
        ga.split_dataset(frame, str(path))
    assert selection_evidence.read(split)["split_id"] == split.stem.split("_")[-1]
    assert list(root.glob(".*.interrupted"))
    with patch.object(provenance, "record_cache_hit") as hit:
        ga.split_dataset(frame, str(path))
        hit.assert_called_once()


def test_ga_fallback_protocol_and_report_rollback(data):
    frame, path, _, _ = data
    ga.CONFIG["genetic_algorithm"]["cross_validation"]["n_folds"] = 20
    train, _, labels, _, _, _ = ga.split_dataset(frame, str(path))
    assert ga.GA_SELECTION is not None
    assert ga.GA_SELECTION["validation_method"] == "train_test_split"
    with patch.object(ga, "evaluate_feature_mask_holdout", return_value="internal") as holdout:
        assert ga.evaluate_feature_mask([1, 1], train, labels) == "internal"
        holdout.assert_called_once()
    root = selection_evidence.training_directory(path.parent, path)
    report = root / ga.CONFIG["genetic_algorithm"]["export"]["results_filename"]
    row = {"timestamp": "2026-01-01_00_00_00", "best_features": '["y"]', "run_index": "best"}
    ga.write_consolidated_csv([row], str(root))
    original = report.read_bytes()
    with patch.object(selection_evidence, "publish", side_effect=MemoryError("before report receipt")):
        with pytest.raises(MemoryError, match="before report receipt"):
            ga.write_consolidated_csv([dict(row, best_features='["other"]')], str(root))
    assert selection_evidence.matches(report, ga.GA_SELECTION)
    assert report.read_bytes() == original
    ga.CONFIG["genetic_algorithm"]["cross_validation"]["n_folds"] = 2
    with pytest.raises(ValueError, match="results_dir"):
        ga.split_dataset(frame, str(path))
    assert report.read_bytes() == original


def test_ga_partial_model_bundle_is_never_deserialized(data):
    frame, path, _, _ = data
    X, test, y, labels, names, _ = ga.split_dataset(frame, str(path))
    publish = selection_evidence.publish

    def interrupt_model(artifact, evidence):
        if str(artifact).endswith("-model.joblib"):
            raise MemoryError("model receipt")
        publish(artifact, evidence)

    with patch.object(selection_evidence, "publish", side_effect=interrupt_model):
        with pytest.raises(MemoryError, match="model receipt"):
            ga.save_results(
                [1, 0],
                names,
                X,
                y,
                str(path),
                metrics=(0.9,) * 6 + (None,) * 6,
                X_test=test,
                y_test=labels,
                best_pop_size=2,
                n_generations=1,
                cxpb=0.5,
                mutpb=0.01,
            )
    with patch.object(ga, "load", side_effect=AssertionError("unsealed model loaded")):
        assert ga.load_exported_artifacts(str(path)) is None
