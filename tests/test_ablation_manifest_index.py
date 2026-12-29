"""Bounded provenance adaptation with only isolated, synthetic Phase 02 records."""

from dataclasses import replace
import json
import os

import pytest

from utils import provenance_store as store
from utils.ablation.manifest_index import load, paths
from utils.ablation.readers import Limits
from utils.provenance_options import Settings

OUTPUT = "d" * 64
LIMITS = Limits()


@pytest.fixture
def settings(tmp_path):
    return Settings(True, tmp_path / "private-folder", "compatibility")


def _write(settings, *, attempt="1", producer="stacking", state="completed", effective=None, **overrides):
    identity = {
        "schema_version": 1,
        "producer": producer,
        "attempt_id": attempt * 32,
        "logical_id": "f" * 64,
        "observed_at": "2026-01-04T15:00:00Z",
    }
    start = dict(
        identity,
        state="started",
        source={"entry_sha256": "a" * 64},
        effective=effective if effective is not None else {"evaluation": {"random_state": 42}},
        unrelated=str(settings.directory),
    )
    first = store.publish(settings.directory, start)
    if state == "started":
        return first, None
    events = [{"role": "input", "sha256": "b" * 64, "size": 30}, {"role": "output", "sha256": OUTPUT, "size": 17}]
    if state == "cached":
        events.append({"role": "cache", "state": "cached", "count": 1})
    final = dict(
        identity,
        state=state,
        start_sha256=store.stable_digest(start),
        cache_hits=int(state == "cached"),
        omitted=0,
        evidence=events,
        effective={"evaluation": {"random_state": 99}},
        private=str(settings.directory),
    )
    return first, store.publish(settings.directory, {**final, **overrides})


def _strict(settings):
    return replace(settings, policy="strict")


def test_discovery_and_output_lookup_preserve_every_bound_attempt(settings):
    expected = [*_write(settings, attempt="2"), *_write(settings), *_write(settings, attempt="3", producer="pca")]
    assert paths(settings, LIMITS) == sorted(expected)
    index = load(_strict(settings), LIMITS)
    assert not index.errors and not index.lookup("b" * 64)
    records = index.lookup(OUTPUT)
    assert [r["attempt_id"] for r in records] == ["1" * 32, "2" * 32]
    assert all(r["effective"] == {"evaluation": {"random_state": 42}} and r["_complete"] for r in records)
    assert "private-folder" not in json.dumps(records)
    assert index.lookup(OUTPUT) is records


def test_unfinished_does_not_hide_success_and_cache_state_is_retained(settings):
    _write(settings, attempt="2", state="started")
    _write(settings)
    _write(settings, attempt="3", state="cached")
    index = load(settings, LIMITS)
    assert not index.errors
    assert [r["state"] for r in index.lookup(OUTPUT)] == ["completed", "cached"]
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


@pytest.mark.parametrize("changes", [{"state": "unknown"}, {"state": "interrupted"}, {"omitted": 1}, {"cache_hits": 1}])
def test_partial_attempts_never_count_as_complete(settings, changes):
    _write(settings, **changes)
    assert load(settings, LIMITS).lookup(OUTPUT)[0]["_complete"] is False
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


def test_standalone_historical_final_cannot_borrow_unlinked_settings(settings):
    _, final = _write(settings)
    record = store.read(final)
    record.pop("start_sha256")
    final.unlink()
    store.publish(settings.directory, record)
    (match,) = load(settings, LIMITS).lookup(OUTPUT)
    assert not match["_complete"] and match["effective"] == {}
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


@pytest.mark.parametrize("mode", ["checksum", "wrong_start", "missing", "schema", "private_extension"])
def test_malformed_attempts_have_generic_diagnostics(settings, mode):
    first, final = _write(settings)
    record = store.read(final)
    if mode == "missing":
        first.unlink()
    else:
        if mode == "wrong_start":
            record["start_sha256"] = "9" * 64
        elif mode == "schema":
            record["schema_version"] = 2
        elif mode == "private_extension":
            record["evidence"][0]["train"] = {"sha256": str(settings.directory), "count": 1}
        final.unlink()
        final.write_bytes(store._encode(record) if mode != "checksum" else b"{}")
    index = load(settings, LIMITS)
    assert not index.lookup(OUTPUT) and index.errors
    assert "private-folder" not in str(index.errors)
    with pytest.raises(ValueError) as error:
        load(_strict(settings), LIMITS)
    assert "private-folder" not in str(error.value)


def test_unrelated_corruption_is_reported(settings):
    _write(settings)
    _, other = _write(settings, attempt="2", producer="pca")
    other.unlink()
    other.write_bytes(b"not JSON")
    index = load(settings, LIMITS)
    assert index.errors and len(index.lookup(OUTPUT)) == 1
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


def test_strip_unknown_strings_even_inside_valid_payloads(settings):
    _write(settings, effective={"dataset": {"source_path": str(settings.directory)}})
    (record,) = load(settings, LIMITS).lookup(OUTPUT)
    assert "private-folder" not in json.dumps(record)
    assert not record["_complete"]


def test_disabled_does_not_touch_store(settings, monkeypatch):
    disabled = replace(_strict(settings), enabled=False)
    monkeypatch.setattr(store, "_directory", lambda *a: pytest.fail("opened disabled store"))
    assert paths(disabled, LIMITS) == []
    assert not load(disabled, LIMITS).errors


def test_missing_is_read_only(settings):
    assert not paths(settings, LIMITS)
    assert not load(settings, LIMITS).errors
    assert not load(settings, LIMITS).lookup(OUTPUT)
    for operation in (paths, load):
        with pytest.raises(ValueError):
            operation(_strict(settings), LIMITS)
    assert not settings.directory.exists()


@pytest.mark.parametrize("kind", ["root", "logical", "attempt", "record", "hardlink", "fifo", "unexpected"])
def test_no_traversal_or_special_files(settings, kind, tmp_path):
    _, final = _write(settings)
    if kind == "fifo":
        final.unlink()
        os.mkfifo(final)
    elif kind == "unexpected":
        (final.parent / "private-folder").touch()
    else:
        source = {"root": settings.directory, "logical": final.parent.parent, "attempt": final.parent}.get(kind, final)
        outside = tmp_path / "outside"
        source.rename(outside)
        if kind == "hardlink":
            os.link(outside, source)
        else:
            source.symlink_to(outside)
    assert paths(settings, LIMITS) == []
    index = load(settings, LIMITS)
    assert index.errors and not index.lookup(OUTPUT)
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


@pytest.mark.parametrize("cap", ["members", "member_bytes", "archive_bytes", "rows", "cells"])
def test_aggregate_limits_never_leave_partial_index(settings, cap):
    first, final = _write(settings)
    _write(settings, attempt="2")
    amount = {"members": 2, "archive_bytes": first.stat().st_size + final.stat().st_size, "rows": 2}.get(cap, 1)
    limits = replace(LIMITS, **{cap: amount})
    index = load(settings, limits)
    assert index.errors and not index.lookup(OUTPUT)
    with pytest.raises(ValueError):
        load(_strict(settings), limits)


def test_concurrent_new_attempt_invalidates_lookup(settings, monkeypatch):
    _write(settings)
    original = store.read

    def read(path):
        record = original(path)
        if path.name == "final.json":
            _write(settings, attempt="2")
        return record

    monkeypatch.setattr(store, "read", read)
    index = load(settings, LIMITS)
    assert index.errors and not index.lookup(OUTPUT)


def test_descriptor_support_required_without_unsafe_fallback(settings, monkeypatch):
    from utils.ablation import manifest_index

    monkeypatch.setattr(manifest_index, "_DESCRIPTOR_SUPPORT", False)
    monkeypatch.setattr(store, "_directory", lambda *a: pytest.fail("attempted unsafe traversal"))
    assert paths(settings, LIMITS) == []
    assert load(settings, LIMITS).errors
    with pytest.raises(ValueError):
        load(_strict(settings), LIMITS)


def test_many_outputs_share_one_bounded_projection(settings):
    outputs = [f"{n:064x}" for n in range(128)]
    _write(
        settings,
        evidence=[
            {"role": "input", "sha256": "1" * 64, "size": 42},
            *({"role": "output", "sha256": digest, "size": 13} for digest in outputs),
        ],
    )
    index = load(_strict(settings), LIMITS)
    records = [index.lookup(digest) for digest in outputs]
    assert all(len(matches) == 1 for matches in records)
    assert all(matches[0] is records[0][0] for matches in records)
