"""Tests for content-bound synthetic identities in Stacking."""

import json
import os

import pytest

from utils.stacking.synthetic_provenance import describe_synthetic_source


def test_replaced_historical_population_changes_identity_even_with_same_size_and_mtime(tmp_path):
    source = tmp_path / "synthetic.csv"
    source.write_bytes(b"x,Label\n1,a\n")
    before = source.stat()
    old = describe_synthetic_source(source)
    source.write_bytes(b"x,Label\n2,a\n")
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    new = describe_synthetic_source(source)
    assert old["size"] == new["size"]
    assert old["mtime_ns"] == new["mtime_ns"]
    assert old["sha256"] != new["sha256"]
    assert "generator_sha256" not in old


def test_verified_sidecar_binds_generator_and_rejects_stale_metadata(tmp_path):
    source = tmp_path / "synthetic.csv"
    source.write_bytes(b"x,Label\n1,a\n")
    manifest = source.with_suffix(".provenance.json")
    population = {"version": 1, "sha256": describe_synthetic_source(source)["sha256"]}
    for generator in ("first", "second"):
        population["generator_sha256"] = generator
        manifest.write_text(json.dumps({"population": population}), encoding="utf-8")
        assert describe_synthetic_source(source)["generator_sha256"] == generator

    source.write_bytes(b"x,Label\n2,a\n")
    with pytest.raises(ValueError, match="does not match"):
        describe_synthetic_source(source)
