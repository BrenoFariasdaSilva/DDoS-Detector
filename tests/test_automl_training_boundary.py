"""Synthetic AutoML studies with fixed holdout membership and no external services."""

import json
from types import SimpleNamespace
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
import pytest
from joblib import parallel_backend

import stacking
from utils import provenance, run_metadata
from utils.stacking import automl_pipeline, automl_protocol


@pytest.fixture
def config(monkeypatch):
    for name in ("send_exception_via_telegram", "send_telegram_message", "log_training_phase"):
        monkeypatch.setattr(stacking, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(stacking, "add_hardware_column", lambda df, cols: df)
    monkeypatch.setattr(run_metadata, "annotate_hardware", lambda frame, **kwargs: frame)
    monkeypatch.setattr(stacking, "generate_csv_and_image", lambda df, path, **kw: df.to_csv(path, index=False))
    monkeypatch.setattr(stacking, "CONFIG", {"automl": {"random_state": 1, "n_trials": 99}})
    settings = stacking.get_default_config()
    settings["automl"].update(random_state=123, n_trials=2, stacking_trials=2, cv_folds=2, timeout=30)
    settings["evaluation"].update(random_state=51, n_jobs=1)
    return stacking.build_experiment_run_config(settings, 2)


def test_failed_candidates_never_win_a_tie_with_real_zero(config, monkeypatch):
    monkeypatch.setattr(stacking, "get_automl_search_spaces", lambda config: {"Decision Tree": {}})

    def fail(*args, **kwargs):
        raise ValueError("not a valid fit")

    monkeypatch.setattr(stacking, "automl_cross_validate_model", fail)
    inputs = (np.arange(20).reshape(-1, 1), np.arange(20) % 2, "toy.csv")
    assert stacking.run_automl_model_search(*inputs, config=config) == (None, None, None)

    def score(*args, **kwargs):
        if args[4].number == 0:
            fail()
        return 0.0

    monkeypatch.setattr(stacking, "automl_cross_validate_model", score)
    name, params, study = stacking.run_automl_model_search(*inputs, config=config)
    assert name == "Decision Tree" and params == {}
    assert study.best_trial.number == 1 and study.best_value == 0.0
    assert [t.state.name for t in study.trials] == ["FAIL", "COMPLETE"]


def test_overlap_is_rejected_before_a_fit():
    with pytest.raises(ValueError, match="overlap"):
        automl_protocol.check_fold(np.array([0, 1]), np.array([1, 3]), 4, 12, 2, 0)
    assert automl_protocol.parameters(SimpleNamespace(params={"model_name": "Tree", "max_depth_none": True})) == {
        "max_depth": None
    }


def test_overlap_rejected_before_search_without_provenance(config, monkeypatch):
    monkeypatch.setattr(provenance, "enabled", lambda: False)
    monkeypatch.setattr(stacking, "train_test_split", lambda rows, **kwargs: (rows[:8], rows[7:9]))
    frame = pd.DataFrame({"x": range(10), "label": [0, 1] * 5})
    with pytest.raises(ValueError, match="overlap"), automl_protocol.raw_split():
        stacking.prepare_automl_training_data(frame, config=config)
    assert not automl_protocol.defer_scaling()


def test_frozen_choices_and_exported_stack_are_independent_of_holdout(config, monkeypatch, tmp_path):
    source = tmp_path / "input.csv"
    frame = pd.DataFrame({"signal": np.arange(60), "value": np.arange(60) % 3, "label": np.arange(60) % 2})
    feature_names = ["signal", "value"]
    root = automl_pipeline._artifact_directory(str(source), "label", feature_names, config, stacking)
    changed = dict(config, automl=dict(config["automl"], n_trials=3))
    assert root != automl_pipeline._artifact_directory(str(source), "label", feature_names, changed, stacking)
    previous = root.parent / "Predictors-v3-fold-scaling-historical"
    previous.mkdir(parents=True)
    (previous / "data").write_text("historical")
    events = []
    choices = []
    scored = []
    evidence = []
    original = stacking.optuna.create_study
    evaluate = stacking.evaluate_automl_model_on_test

    def create_study(**kwargs):
        study = original(**kwargs)
        events.append(kwargs["study_name"])
        if kwargs["study_name"] == "automl_model_search":
            study.enqueue_trial({"model_name": "Decision Tree", "max_depth_none": True})
            study.enqueue_trial({"model_name": "KNN"})
        else:
            study.enqueue_trial({"use_KNN": False, "use_Decision_Tree": False})
            study.enqueue_trial({"use_KNN": True, "use_Decision_Tree": True, "meta_learner": "Logistic Regression"})
        return study

    def final(model, name, X_train, y_train, X_test, y_test, config):
        events.append(name)
        assert events[:2] == ["automl_model_search", "automl_stacking_search"]
        result = evaluate(model, name, X_train, y_train, X_test, y_test, config=config)
        if name == "AutoML_Stacking":
            assert model.cv.random_state == config["automl"]["random_state"]
            assert (
                model.named_estimators_["Decision_Tree"].named_steps["classifier"].random_state == model.cv.random_state
            )
            np.testing.assert_array_equal(X_train[:, 0], np.arange(48))
            scored.append(model.predict(X_test))
        return result

    monkeypatch.setattr(stacking.optuna, "create_study", create_study)
    monkeypatch.setattr(stacking, "evaluate_automl_model_on_test", final)
    monkeypatch.setattr(
        stacking,
        "get_automl_search_spaces",
        lambda config: {"Decision Tree": {"max_depth": ("int_or_none", 1, 3)}, "KNN": {"n_neighbors": ("int", 2, 4)}},
    )
    monkeypatch.setattr(stacking, "train_test_split", lambda rows, **kw: (rows[:48], rows[48:]))
    monkeypatch.setattr(provenance, "enabled", lambda: True)
    monkeypatch.setattr(
        provenance, "record_split", lambda a, b, seed, role="holdout": evidence.append((role, set(a), set(b), seed))
    )
    for jobs, shift in ((1, False), (2, False), (1, True)):
        events.clear()
        evidence.clear()
        config["evaluation"]["n_jobs"] = jobs
        if shift:
            frame.loc[48:, "signal"] += 1000
            frame.loc[48:, "label"] = 1 - frame.loc[48:, "label"]
        frame.to_csv(source, index=False)
        existing = set(root.glob("attempt-*"))
        with parallel_backend(cast(Any, "threading"), n_jobs=jobs):
            stacking.run_automl_pipeline(str(source), frame, feature_names, config=config)
        assert len(events) == 4 and events[-1] == "AutoML_Stacking"
        assert not automl_protocol.defer_scaling()
        assert evidence[0] == ("holdout", set(range(48)), set(range(48, 60)), config["evaluation"]["random_state"])
        assert len(evidence) == 9
        for role, train, val, seed in evidence[1:]:
            assert role == "fold" and seed == config["automl"]["random_state"]
            assert train.isdisjoint(val) and (train | val) <= set(range(48))
        (attempt,) = set(root.glob("attempt-*")) - existing
        (config_file,) = attempt.glob("*_best_config.json")
        exported = json.loads(config_file.read_text())
        settings = exported["automl_settings"]
        summary = exported["search_summary"]
        assert settings["random_state"] == config["automl"]["random_state"] and settings["n_trials"] == 2
        assert summary["stacking_search"]["pruned"] == 1 and summary["stacking_search"]["complete"] == 1
        assert summary["experiment_run"] == 2
        choices.append((exported["best_individual_model"]["hyperparameters"], exported["best_stacking_config"]))
        model = joblib.load(attempt / "AutoML_best_AutoML_Stacking_model.joblib")
        scaler = joblib.load(attempt / "AutoML_best_AutoML_Stacking_scaler.joblib")
        np.testing.assert_array_equal(model.predict(scaler.transform(frame.iloc[48:, :2].to_numpy())), scored[-1])
    assert choices[0] == choices[1] == choices[2]
    assert (previous / "data").read_text() == "historical"
