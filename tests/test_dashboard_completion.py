"""Regression tests for remaining scientific analytics."""


def test_verified_manifest_never_returns_unchecked_bytes(monkeypatch, tmp_path):
    import Dashboards.provenance as provenance
    import pytest

    values = iter([b"first", b"replacement"])
    monkeypatch.setattr(provenance, "read_bytes", lambda *args: next(values))
    monkeypatch.setattr(provenance, "verify_snapshot", lambda *args: [])
    with pytest.raises(ValueError, match="Manifest changed"):
        provenance.verified_member(tmp_path, "Manifest.csv", "Manifest.csv")
