"""Classify synthetic machine conditions through the reusable tabular path."""

import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import stacking
from classifiers import logistic_regression


def test_sensor_example(tmp_path, monkeypatch):
    """Generate readings locally, preserving row order and a final target column."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stacking, "send_exception_via_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "write_memory_phase_event", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "verbose_output", lambda *a, **kw: None)
    rng = np.random.default_rng(37)
    temperature, vibration, noise = rng.integers(0, 100, size=(3, 200))
    label = np.where(temperature + 2 * vibration + noise >= 200, "inspect", "normal")
    frame = pd.DataFrame({"temperature": temperature, "vibration": vibration, "condition": label})
    path = tmp_path / "readings.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    config = {"stacking": {"dataset_file_format": "csv"}, "evaluation": {"random_state": 42, "n_jobs": 1}}
    raw = stacking.load_dataset(str(path), config=config)
    assert raw is not None
    clean = stacking.preprocess_dataframe(raw, config=config)
    pd.testing.assert_frame_equal(clean, frame)
    train, test, y_train, y_test, _, encoder = stacking.prepare_evaluation_data_splits(clean, config=config)
    estimator = logistic_regression.from_stacking_config(config)
    prediction = estimator.fit(train, y_train).predict(test)
    accuracy, _, _, weighted, _, _, macro, _ = stacking.compute_classification_metrics(
        y_test, prediction, encoder.classes_
    )

    # Reconstruct the expected holdout independently from the generated rows.
    features = frame[["temperature", "vibration"]].to_numpy()
    left, right = train_test_split(np.arange(len(label)), test_size=0.2, random_state=42, stratify=label)
    scaler = StandardScaler().fit(features[left])
    reference = LogisticRegression(max_iter=1000, random_state=42, n_jobs=1)
    reference.fit(scaler.transform(features[left]), label[left])
    expected = reference.predict(scaler.transform(features[right]))
    np.testing.assert_array_equal(encoder.inverse_transform(y_test), label[right])
    np.testing.assert_array_equal(encoder.inverse_transform(prediction), expected)
    assert accuracy == accuracy_score(label[right], expected)
    assert weighted == f1_score(label[right], expected, average="weighted")
    assert macro == f1_score(label[right], expected, average="macro")
    print("CSV SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    print("Rows", len(train), len(test), "classes", encoder.classes_.tolist())
    print("Confusion matrix", confusion_matrix(y_test, prediction).tolist())
    print("Accuracy, weighted F1, macro F1", accuracy, weighted, macro)
