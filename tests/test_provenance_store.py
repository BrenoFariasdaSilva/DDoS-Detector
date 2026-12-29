"""Exercise immutable provenance without touching production inputs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import pytest

from utils import provenance_store as store


def record(state="completed", **extra):
    """Use a synthetic attempt with optional future fields."""
    return dict(
        schema_version=1,
        logical_id="a" * 64,
        attempt_id="b" * 32,
        state=state,
        producer="fixture",
        observed_at="2026-01-01T12:00:00Z",
        **extra,
    )


def started():
    return record("started", source={"entry_sha256": "a" * 64})


def linked_final(**extra):
    return record(
        start_sha256=store.stable_digest(started()),
        cache_hits=0,
        omitted=0,
        evidence=[dict(role=role, size=12, sha256="c" * 64) for role in ("input", "output")],
        **extra,
    )


def test_manifest_lifecycle(tmp_path):
    """Only completed evidence satisfies strict verification."""
    root = tmp_path / "new store"
    assert store.verify(root, "compatibility")["status"] == "unknown"
    with pytest.raises(ValueError):
        store.verify(root, "strict")
    assert not root.exists()
    start = store.publish(root, started())
    assert store.verify(root, "compatibility")["unfinished"] == 1
    with pytest.raises(ValueError):
        store.verify(root, "strict")
    data = linked_final(extra={"version": 3})
    final = store.publish(root, data)
    assert store.read(final) == data
    assert start.name == "started.json" and final.name == "final.json"
    assert store.read(start) == started()
    assert store.verify(root, "strict")["records"] == 2
    assert store.publish(root, dict(reversed(list(data.items())))) == final
    with pytest.raises(ValueError):
        store.publish(root, record("interrupted"))
    assert store.read(final) == data


def test_concurrent_publication(tmp_path):
    """Identical writers agree and conflicting writers never replace the winner."""

    def writer(i):
        try:
            return store.publish(tmp_path, record(value=i % 2))
        except ValueError as exc:
            assert "conflict" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(writer, range(40)))
    assert paths.count(None) == 20
    assert store.verify(tmp_path, "compatibility")["partial"] == 1
    with pytest.raises(ValueError):
        store.verify(tmp_path, "strict")
    assert len(list(tmp_path.rglob("*"))) == 3


@pytest.mark.parametrize("state", ["unknown", "interrupted"])
def test_incomplete_final(tmp_path, state):
    """An incomplete final stays immutable across recovery attempts."""
    store.publish(tmp_path, record(state))
    store.publish(tmp_path, {**record("cached"), "attempt_id": "c" * 32})
    summary = store.verify(tmp_path, "compatibility")
    assert summary["cached"] == summary[state] == 1
    assert summary["status"] == "unknown"
    with pytest.raises(ValueError):
        store.verify(tmp_path, "strict")


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("logical_id", "../out"),
        ("attempt_id", "f"),
        ("state", "disabled"),
        ("observed_at", "invalid"),
        ("producer", None),
    ],
)
def test_bad_schema(tmp_path, key, value):
    """Invalid paths or schema never create an attempt."""
    with pytest.raises(ValueError):
        store.publish(tmp_path, {**record(), key: value})
    assert not list(tmp_path.iterdir())


def test_crash_and_corruption(tmp_path, monkeypatch):
    """A failed handoff leaves no published partial file."""

    def fail(*args, **kwargs):
        raise OSError("simulated crash")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", fail)
        with pytest.raises(OSError):
            store.publish(tmp_path, record())
    assert not list(tmp_path.rglob("*.json"))
    store.publish(tmp_path, started())
    final = store.publish(tmp_path, linked_final())
    final.with_name(".pending-" + "1" * 32).write_bytes(b"{")
    assert store.verify(tmp_path, "strict")["completed"] == 1
    final.chmod(0o600)
    original = final.read_bytes()
    for payload in (b"{", original.replace(b"completed", b"cached"), original + original):
        final.write_bytes(payload)
        for policy in ("compatibility", "strict"):
            with pytest.raises(ValueError):
                store.verify(tmp_path, policy)
    with final.open("wb") as stream:
        stream.truncate(store._MAX_BYTES + 1)
    with pytest.raises(ValueError):
        store.read(final)


def test_symlinks_and_special_files(tmp_path):
    """Do not follow a redirected store, directory or file."""
    root = tmp_path / "root"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    with pytest.raises(OSError):
        store.publish(alias, record())
    assert not list(root.iterdir())
    final = store.publish(root, record())
    ref = tmp_path / "other"
    final.rename(ref)
    final.symlink_to(ref)
    with pytest.raises(OSError):
        store.read(final)
    with pytest.raises(OSError):
        store.publish(root, record())
    with pytest.raises(ValueError):
        store.verify(root, "compatibility")
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ValueError):
        store.file_digest(fifo)


def test_streaming(tmp_path, monkeypatch):
    """Refuse mutations and read in bounded chunks."""
    file = tmp_path / "input"
    data = b"x" * (2 * store._CHUNK + 1)
    file.write_bytes(data)
    assert store.file_digest(file) == hashlib.sha256(data).hexdigest()
    assert store.stable_digest({"b": 2, "a": 1}) == hashlib.sha256(b'{"a":1,"b":2}').hexdigest()
    read = os.read

    def append(fd, count):
        assert count <= store._CHUNK
        with file.open("ab") as stream:
            stream.write(b"x")
        return read(fd, count)

    monkeypatch.setattr(os, "read", append)
    with pytest.raises(ValueError):
        store.file_digest(file)


def test_conflicts_and_wrong_location(tmp_path):
    """A valid checksum alone cannot authorize a different origin or path."""
    store.publish(tmp_path, record("started"))
    path = store.publish(tmp_path, {**record(), "producer": "other"})
    with pytest.raises(ValueError):
        store.verify(tmp_path, "compatibility")
    assert json.loads(path.read_bytes())["record"]["producer"] == "other"
    renamed = path.parent.parent / ("e" * 32)
    path.parent.rename(renamed)
    with pytest.raises(ValueError):
        store.read(renamed / path.name)
    with pytest.raises(ValueError):
        store.verify(tmp_path, "other")


def test_start_binding(tmp_path):
    """Check linked evidence on both publication and subsequent inspection."""
    start = started()
    linked = linked_final()
    with pytest.raises(ValueError, match="Missing"):
        store.publish(tmp_path, linked)
    path = store.publish(tmp_path, start)
    with pytest.raises(ValueError, match="Conflicting"):
        store.publish(tmp_path, record(start_sha256="c" * 64))
    final = store.publish(tmp_path, linked)
    assert store.read(final) == linked
    assert store.verify(tmp_path, "strict")["completed"] == 1
    path.rename(path.with_name(".pending-" + "d" * 32))
    with pytest.raises(ValueError):
        store.read(final)
    store.publish(tmp_path, record("started", different=True))
    for policy in ("strict", "compatibility"):
        with pytest.raises(ValueError):
            store.verify(tmp_path, policy)


@pytest.mark.parametrize(
    "change",
    [
        {"omitted": 1},
        {"evidence": []},
        {"evidence": linked_final()["evidence"][:1]},
        {"evidence": linked_final()["evidence"][1:]},
        {"evidence": [*linked_final()["evidence"], {"role": "input", "sha256": None}]},
        {"evidence": [*linked_final()["evidence"], {"role": "fold"}]},
    ],
)
def test_partial_is_not_verified(tmp_path, change):
    store.publish(tmp_path, started())
    store.publish(tmp_path, {**linked_final(), **change})
    summary = store.verify(tmp_path, "compatibility")
    assert summary["status"] == "unknown" and summary["partial"] == 1
    with pytest.raises(ValueError):
        store.verify(tmp_path, "strict")


@pytest.mark.parametrize(
    "change",
    [
        {"cache_hits": -1},
        {"omitted": False},
        {"evidence": "hidden"},
        {"evidence": [None]},
        {"evidence": [{"role": []}]},
        {"evidence": [{"role": "output", "sha256": "broken"}]},
        {"evidence": [{"role": "holdout", "test": {"sha256": "broken"}}]},
        {"evidence": [{"role": "cache", "state": "cached", "count": 1}]},
    ],
)
def test_invalid_observation_rejected(tmp_path, change):
    store.publish(tmp_path, started())
    store.publish(tmp_path, {**linked_final(), **change})
    for policy in ("compatibility", "strict"):
        with pytest.raises(ValueError):
            store.verify(tmp_path, policy)


def test_tuning_and_cache_evidence(tmp_path):
    store.publish(tmp_path, started())
    membership = {"sha256": "e" * 64, "count": 2}
    events = [
        dict(role="tuning", source_sha256="c" * 64, experiment="d" * 64),
        dict(role="cache", count=2, state="cached"),
        dict(role="features", **membership),
        dict(role="validation", train=membership, test=membership),
        dict(role="output", size=23, sha256="f" * 64),
    ]
    store.publish(tmp_path, dict(linked_final(), cache_hits=2, evidence=events))
    assert store.verify(tmp_path, "strict")["status"] == "verified"


def test_refuse_non_dedicated_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for root in (Path("."), Path.cwd()):
        with pytest.raises(ValueError, match="dedicated"):
            store.publish(root, started())
    assert not list(tmp_path.iterdir())
