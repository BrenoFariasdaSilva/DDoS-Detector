"""Tests for content-bound synthetic identities in Stacking."""

import json
import os

import pytest

from utils.stacking.artifact_inputs import (
    describe_source_bytes,
    describe_synthetic_source,
)


def test_changed_and_partial_streams_cannot_produce_descriptors(tmp_path, monkeypatch):
    from utils.stacking import artifact_inputs

    source = tmp_path / "population.csv"
    source.write_bytes(b"x,Label\n1,a\n")
    real_hash = artifact_inputs.sha256_stream

    def mutate(stream):
        digest = real_hash(stream)
        source.write_bytes(b"x,Label\n2,b\n")
        return digest

    monkeypatch.setattr(artifact_inputs, "sha256_stream", mutate)
    with pytest.raises(RuntimeError, match="changed or ended early during hashing"):
        describe_source_bytes(source)

    def partial(stream):
        stream.read(1)
        return "partial"

    monkeypatch.setattr(artifact_inputs, "sha256_stream", partial)
    with pytest.raises(RuntimeError, match="changed or ended early during hashing"):
        describe_source_bytes(source)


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


def test_training_manifest_digest_cannot_attest_to_changed_generator_settings(tmp_path):
    from hashlib import sha256

    source = tmp_path / "synthetic.csv"
    source.write_bytes(b"x,Label\n1,a\n")
    identity = {"settings": {"seed": 42}}
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest = {
        "population": {"version": 1, "sha256": sha256(source.read_bytes()).hexdigest()},
        "identity": identity,
        "sha256": digest,
    }
    path = source.with_suffix(".provenance.json")
    path.write_text(json.dumps(manifest))
    assert describe_synthetic_source(source)["generator_provenance_sha256"] == digest
    identity["settings"]["seed"] = 43
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training descriptor does not match"):
        describe_synthetic_source(source)
