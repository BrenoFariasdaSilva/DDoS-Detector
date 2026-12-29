"""Guard the outer holdout, actual meta-training folds and exact report values."""

import copy
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import stacking
from utils.stacking.statistics_summary import build_summary_rows


def test_observed_folds_and_holdout(monkeypatch):
    """Record the training and prediction identities of each fitted clone."""
    calls = []

    class TracedTree(DecisionTreeClassifier):
        def fit(self, X, y, *args, **kwargs):
            self.seen = tuple(X[:, 0])
            return super().fit(X, y, *args, **kwargs)

        def predict_proba(self, X, *args, **kwargs):
            calls.append((self.seen, tuple(X[:, 0])))
            return super().predict_proba(X, *args, **kwargs)

    monkeypatch.setattr(stacking, "write_memory_phase_event", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "verbose_output", lambda *a, **kw: None)
    ids = np.arange(150)
    labels = np.array(["z", "a", "m"])[ids % 3]
    x = np.column_stack((ids, ids % 7, ids % 11)).astype(float)
    cfg = {"evaluation": {"random_state": 17, "n_jobs": 1}}
    train, test = train_test_split(ids, test_size=0.2, stratify=labels, random_state=17)
    a, b, y, z, scaler, encoder, left, right = stacking.scale_and_split(
        x.copy(), labels, config=cfg, row_metadata=pd.DataFrame({"row": ids})
    )
    expected = StandardScaler().fit(x[train])
    mapping = LabelEncoder().fit(labels[train])
    np.testing.assert_array_equal(scaler.mean_, expected.mean_)
    np.testing.assert_array_equal(encoder.classes_, mapping.classes_)
    for rows, data, target, meta in ((train, a, y, left), (test, b, z, right)):
        np.testing.assert_array_equal(meta.row, rows)
        np.testing.assert_array_equal(data, expected.transform(x[rows]))
        np.testing.assert_array_equal(target, mapping.transform(labels[rows]))

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=17)
    actual = stacking.build_evaluation_stacking_model({"tree": TracedTree(random_state=17)}, config=cfg)
    reference = StackingClassifier(
        estimators=[("tree", make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=17)))],
        final_estimator=RandomForestClassifier(n_estimators=50, random_state=17, n_jobs=1),
        cv=cv,
        n_jobs=1,
    )
    assert actual.final_estimator.get_params() == reference.get_params()["final_estimator"].get_params()
    actual.fit(a, y)
    observed = []
    for fit, valid in cv.split(a, y):
        fold_scaler = StandardScaler().fit(a[fit])
        observed.append((tuple(fold_scaler.transform(a[fit])[:, 0]), tuple(fold_scaler.transform(a[valid])[:, 0])))
    assert calls == observed
    reference.fit(a, y)
    np.testing.assert_array_equal(actual.predict_proba(b), reference.predict_proba(b))
    np.testing.assert_array_equal(actual.predict(b), reference.predict(b))
    final = StandardScaler().fit(a)
    assert calls[-1] == (tuple(final.transform(a)[:, 0]), tuple(final.transform(b)[:, 0]))


def test_sparse_statistics_and_controlled_mismatch():
    """A missing observation changes degrees of freedom even within one group."""
    rows = {
        3: {"accuracy": 0.75, "f1_score": float("nan")},
        1: {"accuracy": 0.5, "f1_score": 0.5},
        2: {"accuracy": 0.25, "f1_score": 0.75},
    }
    group: dict[str, Any] = {"runs": list(rows), "run_rows": rows, "representative": {"dataset": "fixture"}}
    data = {("fixture",): group}
    baseline = build_summary_rows(data)
    row = baseline[0]
    assert row["Runs"] == "1,2,3"
    for label, values in (("Accuracy", [0.5, 0.25, 0.75]), ("Weighted F1-Score", [0.5, 0.75])):
        n = len(values)
        mean = sum(values) / n
        deviation = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
        margin = float(t.ppf(0.975, n - 1)) * (deviation / n**0.5)
        assert row[f"{label} Sample Count"] == n
        assert row[f"{label} 95% CI Lower"] == mean - margin
        assert row[f"{label} 95% CI Upper"] == mean + margin
    assert build_summary_rows(copy.deepcopy(data)) == baseline
    changed = copy.deepcopy(data)
    changed[("fixture",)]["run_rows"][1]["accuracy"] = 0.0
    with pytest.raises(AssertionError):
        assert build_summary_rows(changed) == baseline
    assert build_summary_rows(data) == baseline
