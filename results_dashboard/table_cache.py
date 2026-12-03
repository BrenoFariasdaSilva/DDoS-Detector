"""Bounded process-local parsed result cache keyed by verified file metadata."""

from functools import lru_cache
from pathlib import Path

from results_dashboard.readers import ArtifactError, read_table, safe_path


@lru_cache(maxsize=8)
def _load(root, relative, fingerprint):
    return read_table(Path(root), relative)


def cached_table(root, relative):
    """Invalidate cached reads on identity, size or timestamp changes."""
    path = safe_path(root, relative)
    before = path.stat()
    fingerprint = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    result = _load(str(root), relative, fingerprint)
    after = path.stat()
    if fingerprint != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ArtifactError("Artifact changed during cached read; refresh")
    return result
