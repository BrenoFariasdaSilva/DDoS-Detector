"""
Build verified partition-local sequence windows for LSTM inputs.
"""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


import math
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Never, Optional

import numpy as np
import pandas as pd


class LSTMSequenceMetadataError(ValueError):
    """Raised when row metadata is insufficient for safe LSTM windowing."""


# Only known batch consumers opt in. Ordinary callers retain the public ndarray
# contract, including independent, writable storage after the input is released.
_INDEXED = ContextVar("indexed_lstm_sequences", default=False)
_SCAN_CELLS = 1 << 20
_WRITE_BYTES = 8 << 20


@contextmanager
def indexed_sequences() -> Iterator[None]:
    """Use borrowed rows only within a classifier-owned partition lifetime."""
    token = _INDEXED.set(True)
    try:
        yield
    finally:
        _INDEXED.reset(token)


class SequenceWindows:
    """Gather selected sequences in batch order without copying source rows.

    The caller owns the source partition, including its mapping, through the
    last prediction. The read-only view never changes the owner's write flags.
    Starts point into one concatenated chronological row index. Only verified
    group-local starts are emitted, including when source files are interleaved.
    """

    ndim = 3

    def __init__(self, rows: np.ndarray, positions: np.ndarray, starts: np.ndarray, length: int) -> None:
        """Borrow immutable features and compact chronological descriptors."""
        self.rows = rows.view()
        self.rows.flags.writeable = False
        self.positions = np.lib.stride_tricks.sliding_window_view(positions, length)
        self.starts = starts
        self.starts.flags.writeable = False
        self.shape = (len(starts), length, rows.shape[1])
        self.dtype = rows.dtype

    def __len__(self) -> int:
        """Count emitted windows."""
        return self.shape[0]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Never:
        """Prevent accidental full-population conversion."""
        raise TypeError("Indexed LSTM windows require explicit batch selection")

    def __reduce__(self) -> Never:
        """Prevent accidental transfer of another worker’s source data."""
        raise TypeError("Indexed LSTM windows cannot leave their owning partition")

    def __getitem__(self, indices: Any) -> np.ndarray:
        """Select one batch, preserving duplicates, order and NumPy dtype."""
        return self.rows[self.positions[self.starts[indices]]]


def _array_output(index: SequenceWindows, rng: Optional[np.random.Generator]) -> np.ndarray:
    """Stream public ndarray results to an unlinked file in chronological order.

    Writing complete blocks before mapping handles space failures as I/O
    errors, rather than a SIGBUS from faulting in a sparse writable mapping.
    The returned array and any descendants keep the mapping alive.
    """
    shape, dtype = index.shape, index.dtype
    size = math.prod(shape) * dtype.itemsize
    if not size:
        return np.empty(shape, dtype=dtype)
    chunk = max(1, _WRITE_BYTES // (shape[1] * (shape[2] * dtype.itemsize + 8)))

    def partitions() -> Iterator[tuple[slice, np.ndarray]]:
        for first in range(0, len(index), chunk):
            part = slice(first, first + chunk)
            positions = index.positions[index.starts[part]]
            if rng is not None:
                for row in positions:
                    rng.shuffle(row[:-1])
            yield part, index.rows[positions]

    # Small external requests need no filesystem access. Python object
    # pointers cannot be mapped safely, so preserve the original direct
    # utility's in-memory output for them. Neither path is used in training.
    if size <= _WRITE_BYTES or dtype.hasobject:
        result = np.empty(shape, dtype=dtype)
        for part, values in partitions():
            result[part] = values
            del values
        return result
    if size > shutil.disk_usage(tempfile.gettempdir()).free:
        raise OSError("Insufficient scratch space for LSTM window output")
    with tempfile.TemporaryFile() as stream:
        for _, values in partitions():
            stream.write(memoryview(np.ascontiguousarray(values)).cast("B"))
            del values
        stream.flush()
        return np.asarray(np.memmap(stream, mode="r+", dtype=dtype, shape=shape))


def build_lstm_sequence_windows(
    features: Any,
    labels: Any,
    row_metadata: pd.DataFrame,
    sequence_length: int,
    sequence_stride: int = 1,
    minimum_group_length: Optional[int] = None,
    label_strategy: str = "final_timestep",
    mixed_label_window_policy: str = "keep",
    *,
    shuffle_history_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Convert one already-split partition into source-local chronological windows.

    :param features: Partition feature matrix shaped rows by features.
    :param labels: Partition labels aligned to rows.
    :param row_metadata: DataFrame with source_file and row_order columns aligned to rows.
    :param sequence_length: Number of timesteps per generated window.
    :param sequence_stride: Row stride between window starts inside a group.
    :param minimum_group_length: Minimum rows required per group; defaults to sequence_length.
    :param label_strategy: Supported strategy, final_timestep.
    :param mixed_label_window_policy: keep, drop, or reject.
    :param shuffle_history_seed: Optional ablation seed that permutes only the history in each emitted window.
    :return: Tuple of sequence features, sequence labels, and generation metadata.
    """

    X = np.asarray(features)
    y = np.asarray(labels).reshape(-1)
    if X.ndim != 2:
        raise LSTMSequenceMetadataError(f"LSTM sequence builder requires 2D partition features, got {X.shape}")
    if X.shape[0] != y.shape[0]:
        raise LSTMSequenceMetadataError("LSTM sequence builder requires row-aligned features and labels")
    if row_metadata is None or len(row_metadata) != X.shape[0]:
        raise LSTMSequenceMetadataError("LSTM sequence builder requires row metadata aligned to the active partition")
    if "source_file" not in row_metadata.columns or "row_order" not in row_metadata.columns:
        missing = [name for name in ("source_file", "row_order") if name not in row_metadata.columns]
        raise LSTMSequenceMetadataError(f"LSTM sequence metadata is missing required field(s): {missing}")
    if label_strategy != "final_timestep":
        raise LSTMSequenceMetadataError("Only final_timestep LSTM label alignment is supported")
    if mixed_label_window_policy not in {"keep", "drop", "reject"}:
        raise LSTMSequenceMetadataError("mixed_label_window_policy must be keep, drop, or reject")

    seq_len = int(sequence_length)
    stride = int(sequence_stride)
    min_group = int(minimum_group_length or seq_len)
    if seq_len < 2 or stride < 1 or min_group < seq_len:
        raise LSTMSequenceMetadataError("Invalid LSTM sequence length, stride, or minimum group length")
    if shuffle_history_seed is not None and not 0 <= shuffle_history_seed < 2**32:
        raise LSTMSequenceMetadataError("History shuffle seed must be an unsigned 32-bit integer")
    rng = np.random.default_rng(shuffle_history_seed) if shuffle_history_seed is not None else None

    metadata = row_metadata[["source_file", "row_order"]].reset_index(drop=True)
    metadata["row_order"] = pd.to_numeric(metadata["row_order"], errors="raise")
    total = len(metadata)
    # When stride exceeds length, many short sources can emit more
    # windows than a single source with the same total row count.
    capacity = max(0, (total - seq_len) // min(seq_len, stride) + 1)
    dtype = np.int32 if total <= np.iinfo(np.int32).max else np.int64
    positions = np.empty(total, dtype=dtype)
    starts = np.empty(capacity, dtype=dtype)
    targets = np.empty(capacity, dtype=y.dtype)
    mixed_windows = skipped_groups = discarded_prefix_rows = offset = count = 0
    block = max(1, _SCAN_CELLS // seq_len)

    for _, group in metadata.groupby("source_file", sort=False):
        if len(group) < min_group:
            skipped_groups += 1
            discarded_prefix_rows += len(group)
            continue
        ordered = positions[offset : offset + len(group)]
        ordered[:] = group.sort_values("row_order", kind="mergesort").index
        step = min(stride, len(group))
        candidates = np.lib.stride_tricks.sliding_window_view(ordered, seq_len)[::step]
        for first in range(0, len(candidates), block):
            batch = candidates[first : first + block]
            window_labels = y[batch]
            mixed = ~np.all(window_labels == window_labels[:, -1:], axis=1)
            number = int(mixed.sum())
            mixed_windows += number
            if number and mixed_label_window_policy == "reject":
                raise LSTMSequenceMetadataError("Mixed-label LSTM window encountered with reject policy")
            keep = ~mixed if mixed_label_window_policy == "drop" else slice(None)
            emitted = len(batch) - number if mixed_label_window_policy == "drop" else len(batch)
            last = count + emitted
            starts[count:last] = offset + np.arange(first, first + len(batch), dtype=np.int64)[keep] * step
            targets[count:last] = window_labels[keep, -1]
            count = last
            del window_labels
        offset += len(group)

    if not count:
        raise LSTMSequenceMetadataError(
            "LSTM sequence builder produced no windows; check source grouping and sequence_length"
        )

    index = SequenceWindows(X, positions[:offset], starts[:count], seq_len)
    sequence_features: Any = index if _INDEXED.get() and rng is None else _array_output(index, rng)
    sequence_targets = targets[:count]
    generation_metadata = {
        "chronological_field": "row_order",
        "group_fields": ("source_file",),
        "sequence_source_row_count": int(X.shape[0]),
        "discarded_prefix_rows": int(discarded_prefix_rows),
        "mixed_label_windows": int(mixed_windows),
        "skipped_groups": int(skipped_groups),
        "generated_sequences": int(sequence_features.shape[0]),
    }
    if shuffle_history_seed is not None:
        generation_metadata["shuffle_history_seed"] = shuffle_history_seed
    return sequence_features, sequence_targets, generation_metadata
