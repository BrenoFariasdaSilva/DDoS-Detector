"""RFE must learn each transformation from the permitted training rows only."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import rfe
from utils import selection_evidence, selection_training


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    cfg = rfe.get_default_config()
    cfg["rfe"]["export"]["results_dir"] = str(tmp_path)
    cfg["rfe"]["multiprocessing"]["n_jobs"] = 1
    cfg["rfe"]["cross_validation"]["n_folds"] = 2
    cfg["rfe"]["selection"]["n_features_to_select"] = 1
    monkeypatch.setattr(rfe, "CONFIG", cfg)
    monkeypatch.setattr(rfe, "send_telegram_message", lambda *args: None)
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(rfe.runtime_progress, "emit_progress_record", lambda *args: None)
    monkeypatch.setattr(rfe, "generate_csv_and_image", lambda frame, path, **kwargs: frame.to_csv(path, index=False))


def test_cli_target_before_sanitization_and_filtering(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("dataset:\n  target_column: Label\nrfe: {}\n")
    yaml, _ = rfe.get_config({"config": str(cfg)})
    cli, _ = rfe.get_config({"config": str(cfg), "target_column": "class:truth"})
    frame = pd.DataFrame({"class:truth": ["normal", "attack"], "y": [1, 2], "Label": [0, 1]})
    clean = selection_training.clean_frame(frame, cli, rfe.preprocess_dataframe)
    assert clean.iloc[:, -1].tolist() == ["normal", "attack"]
    assert clean.columns.tolist() == ["y", "Label", "class_truth"]
    assert selection_training.clean_frame(frame, yaml, rfe.preprocess_dataframe).columns[-1] == "Label"
    with pytest.raises(ValueError, match="missing"):
        selection_training.clean_frame(frame.drop(columns="Label"), yaml, rfe.preprocess_dataframe)


def test_frozen_holdout_and_fold_transforms(tmp_path, monkeypatch):
    def frame():
        return pd.DataFrame({"y": np.arange(40), "heldout": np.zeros(40), "Label": ["a", "b"] * 20})

    data = frame()
    train, test = train_test_split(data.index, test_size=0.2, random_state=42, stratify=data.Label)
    source = tmp_path / "input.csv"
    historical = tmp_path / "RFE_Results.csv"
    historical.write_text("pre-existing\n")
    folds = []

    def selector(x, y, **kwargs):
        folds.append((x.copy(), y.copy()))
        assert x.shape == (16, 1)
        assert np.allclose(x.mean(axis=0), 0)
        return SimpleNamespace(ranking_=np.array([1]), support_=np.array([True])), None, 0.0

    monkeypatch.setattr(rfe, "run_rfe_selector", selector)
    for iteration in range(2):
        if iteration:
            data.loc[test, "heldout"] = 1
            data.loc[test, "y"] = -1000
            data.loc[test, "Label"] = "perturbed"
        data.to_csv(source, index=False)
        rfe.CONFIG["rfe"]["export"]["results_dir"] = str(tmp_path / str(iteration))
        with patch.object(selection_training, "train_test_split", return_value=(train.to_numpy(), test.to_numpy())):
            rfe.run_rfe(str(source))
        directory = selection_evidence.training_directory(tmp_path / str(iteration), source)
        report = directory / "RFE_Results.csv"
        expected = selection_evidence.build("rfe", source, "Label", ["y", "heldout"], train, test, 42)
        receipt = selection_evidence.read(report)
        assert all(receipt[k] == v for k, v in expected.items())
        assert receipt["selector_settings"]
        assert "heldout" not in pd.read_csv(report).iloc[0].top_features
    assert historical.read_text() == "pre-existing\n"
    assert len(folds) == 4
    for a, b in zip(folds[:2], folds[2:]):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_rare_class_fallback_never_refits_on_test(tmp_path):
    frame = pd.DataFrame({"y": np.arange(10), "Label": [0] * 9 + [1]})
    source = tmp_path / "rare.csv"
    frame.to_csv(source, index=False)
    with (
        patch.object(rfe, "get_final_model", wraps=rfe.get_final_model) as fit,
        patch.object(rfe, "evaluate_exported_model", wraps=rfe.evaluate_exported_model) as score,
    ):
        rfe.run_rfe(str(source))
    train = fit.call_args.args[1].index
    test = score.call_args.args[2].index
    assert len(train) == 8 and len(test) == 2
    assert not set(train).intersection(test)
    assert score.call_count == 1


def test_duplicate_headers_and_merged_reports_rejected(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("x,x,Label\n1,2,0\n")
    with pytest.raises(ValueError, match="unique"):
        rfe.run_rfe(str(source))
    report = tmp_path / "out.csv"
    report.write_text("historical\n")
    with pytest.raises(ValueError, match="evidence"):
        selection_training.check_report(report, {})
    assert report.read_text() == "historical\n"


def test_rfe_rejects_changed_selector_settings_before_overwriting(tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({"y": np.arange(30), "b": np.arange(30) % 3, "Label": [0, 1] * 15}).to_csv(source, index=False)
    rfe.run_rfe(str(source))
    report = selection_evidence.training_directory(tmp_path, source) / "RFE_Results.csv"
    previous = report.read_bytes(), selection_evidence.receipt(report).read_bytes()
    with patch.object(rfe, "run_rfe_selector", side_effect=AssertionError("selector refitted")):
        for params in ({"step": 2}, {"n_features_to_select": 2}):
            with pytest.raises(ValueError, match="results_dir"):
                rfe.run_rfe(str(source), **params)
    assert previous == (report.read_bytes(), selection_evidence.receipt(report).read_bytes())


def test_rfe_retry_after_model_receipt_interruption(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame({"y": np.arange(30), "Label": [0, 1] * 15}).to_csv(source, index=False)
    rfe.CONFIG["rfe"]["execution"]["skip_train_if_model_exists"] = True
    publish = selection_evidence.publish

    def interrupt_model(artifact, evidence):
        if str(artifact).endswith("-model.joblib"):
            raise MemoryError("model receipt")
        publish(artifact, evidence)

    with patch.object(selection_evidence, "publish", side_effect=interrupt_model):
        with pytest.raises(MemoryError, match="model receipt"):
            rfe.run_rfe(str(source))
    with patch.object(rfe, "load", side_effect=AssertionError("unsealed model loaded")):
        rfe.run_rfe(str(source))
    report = selection_evidence.training_directory(tmp_path, source) / "RFE_Results.csv"
    assert selection_evidence.read(report)["method"] == "rfe"
