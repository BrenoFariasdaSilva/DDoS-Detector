"""Resume only validated descriptor outputs from the same input and settings."""

import json

import numpy as np
import pytest

from utils.descriptor_checkpoint import FileCheckpoint


def checkpoint(root, identity="original"):
    return FileCheckpoint(root / "day.csv", root / "reports" / "summary.csv", identity, root / "plots")


def sample(root, status="completed"):
    cache = checkpoint(root)
    cache.metadata.parent.mkdir()
    record = {"status": status}
    names = (None, None)
    if status == "completed":
        names = tuple(p.name for p in cache.plots)
        record["plots"] = names
        for plot in cache.plots:
            plot.write_bytes(b"generated")
    cache.metadata.write_text(json.dumps(record), encoding="utf-8")
    info = {"t-SNE Plot": names, "t-SNE Status": status, "t-SNE Metadata": cache.metadata.name}
    metrics = [{"rows": np.int64(128)}]
    return cache, info, metrics


@pytest.mark.parametrize("status", ["completed", "skipped"])
def test_resume_round_trip_and_identity(tmp_path, status):
    cache, info, metrics = sample(tmp_path, status)
    assert cache.load() is None
    assert cache.save(info, metrics)
    assert checkpoint(tmp_path).load() == (info, metrics)
    assert checkpoint(tmp_path, "changed").load() is None
    cache.metadata.write_text("{}", encoding="utf-8")
    assert cache.load() is None
    assert not cache.save(info, metrics)


@pytest.mark.parametrize("index", [0, 1])
def test_plot_missing_or_changed(tmp_path, index):
    cache, info, metrics = sample(tmp_path)
    assert cache.save(info, metrics)
    cache.plots[index].write_bytes(b"changed")
    assert cache.load() is None
    cache.plots[index].unlink()
    assert cache.load() is None
    assert not cache.save(info, metrics)


def test_skipped_with_stale_png(tmp_path):
    cache, info, metrics = sample(tmp_path, "skipped")
    assert cache.save(info, metrics)
    cache.plots[0].write_bytes(b"stale")
    assert cache.load() is None
    assert not cache.save(info, metrics)


def test_corrupt_checkpoint_is_ignored(tmp_path):
    cache, info, metrics = sample(tmp_path)
    assert cache.save(info, metrics)
    cache.path.write_bytes(cache.path.read_bytes().replace(b'"rows":128', b'"rows":123'))
    assert cache.load() is None
    cache.path.write_bytes(b'{"payload":')
    assert cache.load() is None


@pytest.mark.parametrize("status", ["failed", "preparing", "fitting"])
def test_incomplete_results_never_reused(tmp_path, status):
    cache, info, metrics = sample(tmp_path, status)
    assert not cache.save(info, metrics)
    assert cache.load() is None
