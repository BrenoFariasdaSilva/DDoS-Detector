"""Reproduce a cold PCA projection when admission interrupts its classifier group."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

RECORD_BYTES = 8192
_scope: ContextVar[tuple[Path, int] | None] = ContextVar("pca_scope", default=None)
_group: ContextVar[tuple | None] = ContextVar("pca_group", default=None)


class _ReplayFailure(BaseException):
    """Bypass the ordinary PCA skip handler on corrupt or unavailable retry evidence."""


@contextmanager
def _integrity() -> Iterator[None]:
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as cause:
        raise _ReplayFailure(str(cause)) from cause


@contextmanager
def replay_scope(directory: Path, run: int) -> Iterator[None]:
    """Use only the coordinator-owned scratch lifetime shared by this run's retries."""
    previous = _scope.set((directory, run))
    group = _group.set(None)
    try:
        yield
    except _ReplayFailure as failure:
        raise RuntimeError(f"PCA retry integrity failure: {failure}") from failure.__cause__
    finally:
        _group.reset(group)
        _scope.reset(previous)


def select_group(key: tuple) -> None:
    """Record the granted HP mode and ratio, which intentionally share the same durable PCA cache."""
    if _scope.get() is not None:
        _group.set(key)


def _fingerprint(*arrays: np.ndarray) -> str:
    """Hash logical row order with a bounded contiguous buffer, including strided SVD output."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype.str)).encode())
        if not array.size:
            continue
        if array.flags.c_contiguous:
            digest.update(memoryview(array).cast("B"))
        else:
            # flat is a C-order iterator. Only its current slice is copied.
            chunk = max(1, 2**20 // array.itemsize)
            for start in range(0, array.size, chunk):
                digest.update(memoryview(array.flat[start : start + chunk]).cast("B"))
    return digest.hexdigest()


class ColdProjection:
    """Keep only RNG and integrity evidence. Never persist training matrices or fitted objects."""

    def __init__(self, context: dict | None) -> None:
        """Find a previous cold computation for this run, group and input identity."""
        self.path: Path | None = None
        self.record: dict[str, Any] = {}
        self.retry = False
        scope, group = _scope.get(), _group.get()
        if scope is None or group is None or group[0] != "PCA Components":
            return
        directory, run = scope
        with _integrity():
            key = hashlib.sha256(json.dumps(group).encode()).hexdigest()
            self.path = directory / f"pca-{run}-{key}.json"
            identity = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode()).hexdigest()
            self.record["identity"] = identity
            if self.path.is_symlink():
                raise ValueError("unexpected PCA marker link")
            try:
                with self.path.open("rb") as stream:
                    evidence = stream.read(RECORD_BYTES + 1)
            except FileNotFoundError:
                return
            if len(evidence) > RECORD_BYTES:
                raise ValueError("oversized PCA marker")
            self.record = json.loads(evidence)
            if self.record["identity"] != identity:
                raise ValueError("PCA input identity changed")
            self.retry = True

    def fit_transform(self, pca: Any, features: np.ndarray) -> np.ndarray:
        """Replay only implicit NumPy randomness, restoring the original estimator parameter."""
        if self.path is None or pca.random_state is not None:
            return pca.fit_transform(features)
        if not self.retry:
            with _integrity():
                state = np.random.get_state()
                if not isinstance(state, tuple):
                    raise ValueError("unsupported NumPy RNG state")
                name, keys, position, has_gauss, cached = state
                self.record["state"] = [name, keys.tolist(), position, has_gauss, cached]
            return pca.fit_transform(features)
        local = np.random.RandomState(0)
        with _integrity():
            name, keys, position, has_gauss, cached = self.record["state"]
            if name != "MT19937" or len(keys) != 624 or not 0 <= position <= 624 or has_gauss not in (0, 1):
                raise ValueError("invalid PCA RNG state")
            local.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
        pca.random_state = local
        try:
            return pca.fit_transform(features)
        finally:
            pca.random_state = None

    def verify(self, pca: Any, train: np.ndarray, test: np.ndarray) -> None:
        """Require exact cold data and transformer replay before any sibling can train."""
        if self.path is None:
            return
        with _integrity():
            fingerprint = _fingerprint(train, test, pca.components_, pca.mean_, pca.singular_values_)
            if self.retry:
                if self.record["fingerprint"] != fingerprint:
                    raise ValueError("PCA projection changed")
                return
            data = json.dumps(
                dict(self.record, fingerprint=fingerprint), allow_nan=False, separators=(",", ":")
            ).encode()
            if len(data) > RECORD_BYTES:
                raise ValueError("oversized PCA marker")
            # A same-directory hard link publishes complete evidence exclusively, with one inode.
            with NamedTemporaryFile(dir=self.path.parent) as stream:
                stream.write(data)
                stream.flush()
                self.path.hardlink_to(stream.name)
