"""Verify training-only PCA selection on bounded, local sensor data."""

import concurrent.futures
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

import pca
from utils import selection_evidence


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Never send notifications, render images or read production configuration."""
    monkeypatch.chdir(tmp_path)
    for name in ("send_telegram_message", "send_exception_via_telegram", "set_runtime_process_name"):
        monkeypatch.setattr(pca, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(pca, "app_cfg", {})
    monkeypatch.setattr(pca, "cfg", pca.get_default_config()["pca"], raising=False)
    monkeypatch.setattr(pca, "CROSS_N_FOLDS", 2)
    monkeypatch.setattr(pca, "N_JOBS", 1)
    monkeypatch.setattr(pca, "populate_hardware_column", lambda frame, **kw: frame.assign(hardware="cpu"))
    monkeypatch.setattr(pca, "generate_csv_and_image", lambda frame, path, **kw: frame.to_csv(path, index=False))
    monkeypatch.delenv(pca.SUPERVISED_ENV, raising=False)


def sensors():
    """Return a reproducible, unrelated two-class fixture."""
    return pd.DataFrame({"temperature": range(40), "vibration": np.arange(40) % 7, "label": ["a", "b"] * 20})


def test_target_precedence_and_order(monkeypatch):
    frame = sensors().rename(columns={"temperature": "y"})
    frame[["y", "label", "vibration"]].to_csv("data.csv", index=False)
    Path("profile.yaml").write_text("dataset: {target_column: y}")
    with pytest.raises(ValueError, match="Ambiguous"):
        pca.load_and_prepare_pca_dataset("data.csv", True)
    monkeypatch.setattr(sys, "argv", ["pca.py", "--config", "profile.yaml"])
    monkeypatch.setattr(pca, "app_cfg", pca.get_config()[0])
    data = pca.load_and_prepare_pca_dataset("data.csv", True)
    assert data is not None and data[1].name == "y"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--target-column", "label"])
    monkeypatch.setattr(pca, "app_cfg", pca.get_config()[0])
    data = pca.load_and_prepare_pca_dataset("data.csv", True)
    assert data is not None
    x, y = data
    assert list(x) == ["y", "vibration"] and y.name == "label"
    Path("data.csv").write_text("a,a,label\n1,2,0\n")
    with pytest.raises(ValueError, match="unique"):
        pca.load_and_prepare_pca_dataset("data.csv", True)


@pytest.mark.parametrize("scale", [True, False])
def test_fold_fit_isolation_and_holdout_perturbation(monkeypatch, scale):
    frame = sensors()
    train, test, y, labels, _ = pca.scale_and_split(frame.iloc[:, :-1], frame.label, scale_data=False)
    train = np.column_stack([train, np.zeros(len(train))])
    test = np.column_stack([test, np.ones(len(test))])
    observed = []
    original = pca.PCA.fit_transform

    def spy(self, x, *args, **kwargs):
        observed.append(x.copy())
        return original(self, x, *args, **kwargs)

    monkeypatch.setattr(pca.PCA, "fit_transform", spy)

    def fit(holdout, target):
        return pca.apply_pca_and_evaluate(
            train, y, holdout, target, 2, cv_folds=2, scale_data=scale, remove_zero_variance=True
        )

    first = fit(test, labels)
    second = fit(test * 1000, labels.iloc[::-1])
    assert [x.shape for x in observed] == [(16, 2), (16, 2), (32, 2)] * 2
    for a, b in zip(observed[:3], observed[3:], strict=True):
        np.testing.assert_array_equal(a, b)
        if scale:
            np.testing.assert_allclose(a.mean(axis=0), 0, atol=1e-12)
    assert first["cv_f1_score"] == second["cv_f1_score"]
    assert first["feature_mask"].tolist() == [True, True, False]
    if scale:
        assert first["scaler"].n_samples_seen_ == 32
        np.testing.assert_array_equal(first["scaler"].mean_, train[:, :2].mean(axis=0))
    else:
        assert first["scaler"] is None


def test_selection_export_and_reuse(monkeypatch):
    """The comparison only scores one candidate against the real holdout."""
    source = "sensors.csv"
    sensors().to_csv(source, index=False)
    base = Path("Feature_Analysis/PCA")
    base.mkdir(parents=True)
    legacy = base / "PCA_Results.csv"
    legacy.write_text("historical")
    directory = selection_evidence.training_directory(base, source)
    report = directory / legacy.name
    pca.run_pca_analysis(source, [1, 2, 1], parallel=False)
    rows = pd.read_csv(report)
    assert rows.n_components.tolist() == [1, 2]
    assert rows["test_f1_score"].notna().sum() == 1
    assert rows["test_f1_score"].dropna().index.tolist() == [rows["cv_f1_score"].idxmax()]
    assert rows.cv_method.unique().tolist() == ["StratifiedKFold(n_splits=2)"]
    evidence = selection_evidence.read(report)
    assert evidence["train"]["count"] == 32 and evidence["test"]["count"] == 8
    assert legacy.read_text() == "historical"
    assert len(list((directory / "Models").glob("*.joblib"))) == 4
    monkeypatch.setattr(pca, "SKIP_TRAIN_IF_MODEL_EXISTS", True)
    monkeypatch.setattr(pca, "execute_pca_sequential", lambda *a, **k: pytest.fail("unexpected refit"))
    pca.run_pca_analysis(source, [1, 2], parallel=False)
    with pytest.raises(ValueError, match="results_dir"):
        pca.run_pca_analysis(source, [1, 2], parallel=False, scale_data=False)
    assert selection_evidence.read(report) == evidence


def test_parallel_contract(monkeypatch):
    """Exercise executor forwarding with isolated in-process collaborators."""
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    frame = sensors()
    args = (frame.iloc[:, :-1].to_numpy(), frame.label, None, None, [1, 2], None)
    serial = pca.execute_pca_sequential(*args, random_state=42, scale_data=True, remove_zero_variance=True)
    parallel, success = pca.execute_pca_parallel(
        *args, max_workers=2, random_state=42, scale_data=True, remove_zero_variance=True
    )
    assert success
    for a, b in zip(serial, parallel, strict=True):
        assert a["cv_f1_score"] == b["cv_f1_score"]
        np.testing.assert_array_equal(a["pca_object"].components_, b["pca_object"].components_)
        assert b["test_f1_score"] is None


def test_cv_tie_ignores_test_scores_and_order():
    rows = [
        {"n_components": 2, "cv_f1_score": 0.7, "test_f1_score": 1.0},
        {"n_components": 1, "cv_f1_score": 0.7, "test_f1_score": 0.0},
    ]
    assert pca._cv_winner(rows) == pca._cv_winner(rows[::-1]) == rows[1]


@pytest.mark.parametrize("suffix", [".csv", ".pkl", "-scaler.joblib", "-model.joblib"])
def test_pca_retry_recovers_between_output_and_receipt(monkeypatch, suffix):
    source = "sensors.csv"
    sensors().to_csv(source, index=False)
    directory = selection_evidence.training_directory("Feature_Analysis/PCA", source)
    report = directory / "PCA_Results.csv"
    publish = selection_evidence.publish
    interrupted = []

    def fail(path, record):
        if path.name.endswith(suffix):
            assert path.is_file()
            interrupted.append(path)
            raise MemoryError("before receipt")
        publish(path, record)

    monkeypatch.setattr(pca, "SKIP_TRAIN_IF_MODEL_EXISTS", True)
    with monkeypatch.context() as patch:
        patch.setattr(selection_evidence, "publish", fail)
        with pytest.raises(MemoryError, match="before receipt"):
            pca.run_pca_analysis(source, [1], parallel=False)
    marker = selection_evidence.receipt(interrupted[0]).with_suffix(".pending")
    assert marker.exists()
    pca.run_pca_analysis(source, [1], parallel=False)
    assert not marker.exists()
    evidence = selection_evidence.read(report)
    assert pca._verified_outputs(report, source, evidence)
    for model in (directory / "Models").iterdir():
        if model.suffix in {".pkl", ".joblib"}:
            assert selection_evidence.read(model) == evidence
