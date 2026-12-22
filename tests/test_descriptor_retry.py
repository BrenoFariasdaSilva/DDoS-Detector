"""Retry must keep only verified, comparable file projections."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import sklearn
from PIL import Image

from utils.descriptor_checkpoint import FileCheckpoint
from utils.descriptor_retry import restore_file

LEGACY = "650c4ba13e9a5a4954ccf120c861020751ec01fe16b56557723b2ac9507fe8e9"
CURRENT = "b" * 64
SHA = "a" * 64
HEADERS = {"a.csv": ["x", "Label"]}
SETTINGS = dict(dataset_labels={}, benign_labels={}, dataset_tsne=True, retry_skipped=True, tsne_max_samples=100000)


def _checkpoint(root, section, code=CURRENT):
    context = json.dumps(
        [
            {"dataset_descriptor": section},
            True,
            list(HEADERS.items()),
            code,
            np.__version__,
            pd.__version__,
            sklearn.__version__,
        ],
        sort_keys=True,
    )
    identity = hashlib.sha256(f"{context}|{SHA}|0".encode()).hexdigest()
    return FileCheckpoint(root / "a.csv", root / "report.csv", identity, root)


def _save(root, code=LEGACY, section=None, skipped=False, edit=None):
    if section is None:
        section = dict(tsne_max_samples=50000)
    checkpoint = _checkpoint(root, section, code)
    plots = [None, None] if skipped else [p.name for p in checkpoint.plots]
    if not skipped:
        for path in checkpoint.plots:
            Image.new("RGB", (3, 3)).save(path)
    classes = [
        dict(label="A", population=501, selected=51, passed=True, relative_error=0.01),
        dict(label="B", population=499, selected=50, passed=True, relative_error=0.005),
    ]
    record = dict(
        status="skipped" if skipped else "completed",
        plots=plots,
        seed=42,
        source_sha256=SHA,
        implementation_sha256=code,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        tsne_max_samples=section["tsne_max_samples"],
        tsne_jobs=1,
        tsne_max_iter=1000,
        initial_target=2000,
        perplexity=30,
        requested_label="Label",
        features=["x"],
        label_column="Label",
        positions_sha256="c" * 64,
        population=1000,
        selected=101,
        attempts=[dict(size=101, classes=classes)],
    )
    if edit:
        edit(record, classes)
    checkpoint.metadata.write_text(json.dumps(record))
    info = {
        "t-SNE Status": record["status"],
        "t-SNE Metadata": checkpoint.metadata.name,
        "t-SNE Plot": plots,
        "t-SNE Samples": 101,
    }
    assert checkpoint.save(info, [{"rows": 1000}])


def _restore(root, section=SETTINGS, sha=SHA, augmented=0):
    checkpoint = _checkpoint(root, section)
    original = checkpoint.identity.copy()
    result = restore_file(checkpoint, {"dataset_descriptor": section}, True, HEADERS, CURRENT, sha, augmented)
    assert original == checkpoint.identity
    return result


@pytest.mark.parametrize("retry", [True, False, None])
def test_reuse_current_verified_success_with_larger_cap(tmp_path, retry):
    previous = dict(SETTINGS, tsne_max_samples=50000, retry_skipped=retry)
    if retry is None:
        del previous["retry_skipped"]
    _save(tmp_path, CURRENT, previous)
    info, metrics = _restore(tmp_path)
    assert info["t-SNE Plot"] == ("TSNE_2D_a.png", "TSNE_3D_a.png")
    assert metrics == [{"rows": 1000}]
    assert _restore(tmp_path, dict(SETTINGS, retry_skipped=False)) is None


def test_legacy_reuse_requires_exact_remaining_context_and_artifacts(tmp_path):
    _save(tmp_path)
    assert _restore(tmp_path, dict(SETTINGS, tsne_max_samples=101))
    assert _restore(tmp_path, dict(SETTINGS, tsne_max_samples=100)) is None
    assert _restore(tmp_path, dict(SETTINGS, round_decimals=2)) is None
    assert _restore(tmp_path, dict(SETTINGS, class_column_name="Category")) is None
    assert _restore(tmp_path, augmented=123) is None
    assert _restore(tmp_path, sha="f" * 64) is None
    checkpoint = _checkpoint(tmp_path, SETTINGS)
    checkpoint.plots[1].write_bytes(b"corrupt")
    assert _restore(tmp_path) is None
    _save(tmp_path)
    checkpoint.metadata.write_text("{")
    assert _restore(tmp_path) is None


@pytest.mark.parametrize(
    "edit",
    [
        lambda r, c: r.update(seed=0),
        lambda r, c: r.update(features=["x", "Category"]),
        lambda r, c: r.update(features=["x", "#Category"]),
        lambda r, c: r.update(numpy="incompatible"),
        lambda r, c: r.update(attempts=[]),
        lambda r, c: r.update(positions_sha256=None),
        lambda r, c: c[0].update(relative_error=0.010001),
        lambda r, c: c[1].update(relative_error=None),
        lambda r, c: c[1].update(passed=False),
        lambda r, c: c[1].update(label="A"),
        lambda r, c: (c[0].update(selected=50), c[1].update(selected=51)),
    ],
)
def test_invalid_evidence_even_with_matching_hashes(tmp_path, edit):
    _save(tmp_path, edit=edit)
    assert _restore(tmp_path) is None


def test_unknown_implementation_rejected(tmp_path):
    _save(tmp_path, "d" * 64)
    assert _restore(tmp_path) is None


def test_exact_skip_is_restored_only_outside_retry(tmp_path):
    _save(tmp_path, CURRENT, SETTINGS, skipped=True)
    assert _restore(tmp_path) is None
    normal = dict(SETTINGS, retry_skipped=False)
    _save(tmp_path, CURRENT, normal, skipped=True)
    assert _restore(tmp_path, normal)[0]["t-SNE Status"] == "skipped"


def test_previous_deterministic_run_only_reused_with_same_target_and_scan_boundaries(tmp_path):
    from utils.descriptor_retry import _DETERMINISTIC

    old = dict(SETTINGS, retry_skipped=False, descriptor_memory_mb=4096)
    _save(tmp_path, _DETERMINISTIC, old)
    new = dict(SETTINGS, tsne_drop_empty_columns=True, descriptor_memory_mb=12288, tsne_max_samples=500000)
    assert _restore(tmp_path, new)
    assert _restore(tmp_path, dict(new, descriptor_memory_mb=512)) is None
    _save(tmp_path, _DETERMINISTIC, old, edit=lambda r, c: r.update(label_column="Unexpected"))
    assert _restore(tmp_path, new) is None
