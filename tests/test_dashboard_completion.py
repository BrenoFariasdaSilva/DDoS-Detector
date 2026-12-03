"""Regression tests for remaining scientific analytics."""


def test_verified_manifest_never_returns_unchecked_bytes(monkeypatch, tmp_path):
    import Dashboards.provenance as provenance
    import pytest

    values = iter([b"first", b"replacement"])
    monkeypatch.setattr(provenance, "read_bytes", lambda *args: next(values))
    monkeypatch.setattr(provenance, "verify_snapshot", lambda *args: [])
    with pytest.raises(ValueError, match="Manifest changed"):
        provenance.verified_member(tmp_path, "Manifest.csv", "Manifest.csv")


def test_hpo_boolean_and_known_domains():
    import pandas as pd
    from Dashboards.research.hpo import hpo_analyses
    from Dashboards.research.metric_validation import metric_number

    frame = pd.DataFrame({"trial_hash": ["a", "b"], "model_name": ["RF"] * 2,
                          "feature_set": ["full"] * 2, "f1_score": [True, 0.0],
                          "timestamp_full": ["2026-01-01", "2026-01-02"]})
    result = hpo_analyses(frame)
    assert result[0].frame.f1_score.tolist() == [0.0]
    assert metric_number("macro_recall", 1.01) is None
    assert metric_number("batch_seconds", -1) is None
    assert metric_number("selected_count", 1.5) is None
