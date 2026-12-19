"""Gather stratified rows directly into the two run-local scaler inputs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np

from utils.stacking.disk_arrays import allocate_matrix, close_matrix

_destination: ContextVar[SplitStorage | None] = ContextVar("split_storage", default=None)


class SplitStorage:
    """Publish only complete train and test matrices owned by this split cache."""

    def __init__(self, directory: Path):
        """Bind to the run directory owned by CombinedRunSplits."""
        self.directory = directory
        self.files: list[tuple[Path, tuple[int, int], np.dtype]] = []
        self.writers: list[np.memmap] = []

    def allocate(self, shape: tuple[int, int], dtype: np.dtype) -> np.memmap:
        """Reserve a private file before the first write."""
        path = self.directory / f"partition-{len(self.files)}.dat"
        matrix = allocate_matrix(path, shape, dtype)
        self.writers.append(matrix)
        self.files.append((path, shape, dtype))
        return matrix

    @contextmanager
    def preparing(self) -> Iterator[None]:
        """Keep the existing public preparation callback and restore scope on every exit."""
        if self.files or self.writers:
            raise RuntimeError("Split writer already in use")
        token = _destination.set(self)
        try:
            with ExitStack() as cleanup:
                try:
                    yield
                finally:
                    while self.writers:
                        cleanup.callback(close_matrix, self.writers.pop())
        except BaseException:
            self.discard()
            raise
        finally:
            _destination.reset(token)

    def discard(self) -> None:
        """Remove only the destinations allocated by this attempt."""
        for path, _, _ in self.files:
            path.unlink(missing_ok=True)
        self.files.clear()

    def mapped(self, result: tuple) -> bool:
        """Require the transform to retain the exact two buffers before reusing them."""
        return len(self.writers) == 2 and all(
            value.shape == writer.shape
            and value.dtype == writer.dtype
            and value.flags.c_contiguous
            and np.shares_memory(value, writer)
            for value, writer in zip(result[:2], self.writers, strict=True)
        )

    def reopen(self) -> tuple:
        """Isolate in-place estimator changes from later groups."""
        return tuple(np.memmap(path, mode="c", dtype=dtype, shape=shape) for path, shape, dtype in self.files)


class Predictors:
    """Retain ordered numeric column views until both gathers finish."""

    ndim = 2

    def __init__(self, frame: Any, columns: list, dtype: np.dtype, chunk: int, threshold: int):
        """Borrow only the feature vectors needed by the established scaler."""
        self.shape = (len(frame), len(columns))
        self.dtype = dtype
        self.columns = tuple(frame[column].to_numpy(copy=False) for column in columns)
        self.chunk = chunk
        self.destination = (
            _destination.get()
            if dtype in (np.dtype("float32"), np.dtype("float64"))
            and len(frame) * len(columns) * dtype.itemsize >= threshold
            else None
        )

    def __getitem__(self, indices: np.ndarray) -> np.ndarray:
        """Gather one ordered partition, with just one chunk of one column in flight."""
        shape = (len(indices), self.shape[1])
        matrix = self.destination.allocate(shape, self.dtype) if self.destination else np.empty(shape, dtype=self.dtype)
        for start in range(0, len(indices), self.chunk):
            rows = indices[start : start + self.chunk]
            for i, column in enumerate(self.columns):
                matrix[start : start + len(rows), i] = column[rows]
        return matrix


def predictors(frame: Any, columns: list, config: dict) -> Any:
    """Preserve pandas promotion and fall back for extensions or ambiguous column names."""
    if not columns or not frame.columns.is_unique:
        return frame[columns]
    sample = frame.iloc[:0][columns]
    dtype = sample.to_numpy(copy=False).dtype
    if dtype.kind not in "iuf" or not all(isinstance(d, np.dtype) for d in sample.dtypes):
        return frame[columns]
    settings = config.get("stacking", {}).get("memory_management", {})
    return Predictors(
        frame,
        columns,
        dtype,
        max(1, int(settings.get("process_memmap_chunk_rows", 100000))),
        int(settings.get("spill_min_array_nbytes", 1 << 30) or 0),
    )


SCALER_COLUMNS = 8


def fit_split_scaler(scaler: Any, train: np.ndarray) -> None:
    """Bound dense scaler scratch without streaming or resampling training rows.

    StandardScaler reduces each column independently. Keep axis zero strided
    throughout, including inside sklearn's centered residuals. A singleton
    tile would instead let NumPy switch to a pairwise contiguous reduction.
    """
    width = train.shape[1]
    if not isinstance(train, np.memmap) or width <= SCALER_COLUMNS or not train.flags.c_contiguous:
        scaler.fit(train)
        return

    # Every fit receives the complete original training partition for its
    # columns. Preserve the standard fitted object for full-width transforms,
    # including augmentation and serialized model recovery.
    parts = []
    counts = []
    start = 0
    while start < width:
        stop = min(width, start + SCALER_COLUMNS)
        if width - stop == 1:
            stop -= 1
        part = type(scaler)().fit(train[:, start:stop])
        parts.append(part)
        counts.append(np.broadcast_to(part.n_samples_seen_, (stop - start,)))
        start = stop
    scaler.n_features_in_ = width
    seen = np.concatenate(counts)
    scaler.n_samples_seen_ = seen[0] if np.ptp(seen) == 0 else seen
    for key in ("mean_", "var_", "scale_"):
        setattr(scaler, key, np.concatenate([getattr(part, key) for part in parts]))
