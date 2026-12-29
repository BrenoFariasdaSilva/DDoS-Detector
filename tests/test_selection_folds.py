"""Synthetic training-only fold checks. No producer startup or artifact publication."""

import json
import pickle
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from utils.stacking.automl_pipeline import _artifact_directory, automl_cross_validate_model
from utils.stacking.feature_matrix_preparation import build_evaluation_stacking_model
from utils.stacking.fold_preprocessing import (
    capture_training,
    fit_projected_ensemble,
    fold_estimator,
    projection_scope,
    search_input,
    training_scope,
)


class Probe(BaseEstimator):
    fits: list = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fits.append((self, X.copy()))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_automl_fits_fresh_estimator_and_raw_scaler_per_fold():
    runtime = SimpleNamespace(
        np=np,
        StratifiedKFold=StratifiedKFold,
        StackingClassifier=StackingClassifier,
        f1_score=f1_score,
        Any=Any,
        cast=cast,
    )
    x = np.arange(48.0).reshape(24, 2)
    y = np.arange(len(x)) % 2
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
    prototype = Probe()
    for shift in (0, 1e20):
        data = x.copy()
        data[folds[0][1]] += shift
        Probe.fits.clear()
        with training_scope():
            capture_training(data)
            scaled = StandardScaler().fit_transform(data)
            automl_cross_validate_model(prototype, scaled, y, 3, None, {}, _runtime=cast(Any, runtime))
        assert search_input(scaled) is scaled
        assert len({id(model) for model, _ in Probe.fits}) == 3
        for (model, features), (train, _) in zip(Probe.fits, folds, strict=True):
            assert model is not prototype
            np.testing.assert_allclose(features, StandardScaler().fit_transform(data[train]))
    Probe.fits.clear()


def test_ensemble_uses_fold_scalers_and_a_distinct_parameter_schema():
    model = build_evaluation_stacking_model(
        {"base": LogisticRegression(), "SVM": LogisticRegression()},
        {},
        CONFIG={},
        send_exception_via_telegram=lambda *args: None,
    )
    assert [name for name, _ in model.estimators] == ["base"]
    assert "base__fold_scaler_v1" in clone(model).get_params()
    assert "base__fold_scaler_v1" not in StackingClassifier(estimators=[("base", LogisticRegression())]).get_params()
    x = np.random.default_rng(123).normal(size=(36, 3))
    model.fit(x, np.arange(len(x)) % 2)
    assert cast(Any, model.estimators_[0]).named_steps["fold_scaler_v1"].n_samples_seen_ == len(x)


def test_inner_projection_excludes_validation_and_synthetic_rows(monkeypatch):
    data = np.random.default_rng(123).normal(size=(36, 5))
    labels = np.arange(len(data)) % 2
    cv = StratifiedKFold(n_splits=3, random_state=4, shuffle=True)
    folds = list(cv.split(data, labels))
    original = PCA.fit
    fits = []

    def record(self, X, y=None):
        fits.append(X.copy())
        return original(self, X, y)

    monkeypatch.setattr(PCA, "fit", record)
    for shift in (0, 1000):
        fits.clear()
        current = data.copy()
        current[folds[0][1]] += shift
        current[30:] -= 100
        basis = PCA(2, svd_solver="full").fit(current[:30])
        projected = pd.DataFrame(basis.transform(current), columns=["PC1", "PC2"], index=[100] * len(current))
        fits.clear()
        model = StackingClassifier(estimators=[("base", fold_estimator(LogisticRegression()))], cv=cv)
        with projection_scope(current, basis, 30):
            fit_projected_ensemble(model, projected, labels, {})
        assert len(fits) == len(folds)
        for matrix, (train, _) in zip(fits, folds, strict=True):
            np.testing.assert_allclose(matrix, StandardScaler().fit_transform(current[train[train < 30]]))
        payload = pickle.dumps(model)
        assert b"TrainingMatrices" not in payload and b"ProjectionSource" not in payload
        assert np.array_equal(model.predict(projected), pickle.loads(payload).predict(projected))
        with pytest.raises(ValueError, match="pre-projection"):
            fit_projected_ensemble(model, projected, labels, {})


def test_fold_projection_rejects_insufficient_original_rows():
    source = np.arange(60.0).reshape(12, 5)
    projected = np.ones((12, 3))
    model = StackingClassifier(estimators=[("base", fold_estimator(LogisticRegression()))], cv=3)
    with projection_scope(source, PCA(3), 3), pytest.raises(ValueError, match="original training population"):
        fit_projected_ensemble(model, projected, np.arange(12) % 2, {})
    assert "base__fold_projection" not in model.get_params()


def test_automl_fold_exports_are_separate_from_predictors_v2(tmp_path):
    from hashlib import sha256
    from pathlib import Path

    runtime = SimpleNamespace(json=json, Path=Path, get_stacking_output_dir=lambda *args: tmp_path)
    previous = sha256(json.dumps(["sample.csv", 1, "label", ["x", "y"]]).encode()).hexdigest()[:24]
    old = tmp_path / "AutoML" / f"Predictors-v2-{previous}"
    old.mkdir(parents=True)
    (old / "results.csv").write_text("previous")
    current = _artifact_directory("sample.csv", "label", ["x", "y"], {}, runtime)
    assert current != old and (old / "results.csv").read_text() == "previous"


@pytest.mark.parametrize("backend, originals", [("threading", None), ("loky", 30)])
def test_deferred_pca_worker_fit_with_progress(tmp_path, backend, originals):
    """A run worker builds the scope before sklearn distributes its inner folds."""
    from contextlib import closing, nullcontext
    from unittest.mock import MagicMock

    from joblib import parallel_config
    from utils.stacking.classifier_execution import fit_classifier_with_progress
    from utils.stacking.dataset_evaluation import iterate_feature_sets_sequentially

    rng = np.random.default_rng(34)
    path = tmp_path / "pre-projection.npy"
    np.save(path, rng.normal(size=(36, 5)))
    source = np.load(path, mmap_mode="r")
    holdout = rng.normal(size=(9, 5))
    data = {"X_train_scaled": source, "X_test_scaled": holdout}
    runtime = MagicMock()
    runtime.assert_predictive_feature_schema = lambda names, *a, **kw: names
    runtime.list_grid_feature_modes.return_value = ["PCA Components"]
    runtime.build_training_progress.return_value = nullcontext()
    runtime.cleanup_feature_source_arrays.side_effect = lambda arrays, **kw: arrays.clear()

    def project(training, testing, count, file, **kwargs):
        assert kwargs["fit_row_count"] == originals
        basis = PCA(count, svd_solver="full").fit(training[:originals])
        return basis.transform(training), basis.transform(testing), basis

    runtime.apply_pca_transformation.side_effect = project
    stream = iterate_feature_sets_sequentially(
        data,
        list("abcde"),
        None,
        2,
        None,
        None,
        "synthetic.csv",
        {"_stacking_folds": True},
        {},
        target_feature_mode="PCA Components",
        pca_fit_row_count=originals,
        _runtime=runtime,
    )
    model = StackingClassifier(estimators=[("base", fold_estimator(LogisticRegression()))], cv=3, n_jobs=2)
    with closing(stream), parallel_config(backend=backend):
        name, train, test, _, _ = next(stream)
        assert data["X_train_scaled"] is source
        fitted = fit_classifier_with_progress(
            model, train, np.arange(len(train)) % 2, name, "StackingClassifier", _runtime=runtime
        )
        assert runtime.build_training_progress.call_args.kwargs["heartbeat"]
        assert fitted.predict(test).shape == (len(test),)
    assert not data
    assert b"TrainingMatrices" not in pickle.dumps(fitted)
    with pytest.raises(ValueError, match="pre-projection"):
        fit_projected_ensemble(clone(model), train, np.arange(len(train)) % 2, {})


def test_injected_passthrough_cannot_expose_row_positions():
    data = np.random.default_rng(12).normal(size=(24, 3))
    projection = PCA(2).fit(data)
    model = StackingClassifier(estimators=[("base", fold_estimator(LogisticRegression()))], passthrough=True)
    with projection_scope(data, projection, None), pytest.raises(ValueError, match="row positions"):
        fit_projected_ensemble(model, projection.transform(data), np.arange(len(data)) % 2, {})


def test_persistent_feature_processes_exclude_ensemble_before_fit():
    from utils.stacking.worker_lifecycle import run_persistent_feature_set_grid

    runtime = SimpleNamespace(persistent_feature_set_processes_enabled=lambda *args, **kw: True)
    with pytest.raises(ValueError, match="require stacking.methods.stacking=false"):
        run_persistent_feature_set_grid(
            [None],
            "sample.csv",
            [],
            None,
            ["a", "b"],
            None,
            1,
            None,
            [],
            [],
            [],
            [("PCA Components", False, None, "StackingClassifier")],
            "separate_files",
            "Original",
            {"stacking": {"methods": {"stacking": True}}},
            _runtime=runtime,
        )
