"""Bounded observational checks of conversion input and output files."""

import csv
import hashlib
import io
import os
import stat
from pathlib import Path

MAX_VERIFY_BYTES = 32 * 1024**2


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def bounded_snapshot(path):
    """Return status, size and immutable bytes without following final symlinks."""
    path = Path(path)
    try:
        original = path.lstat()
        if not stat.S_ISREG(original.st_mode):
            return "not_regular", None, None
        if original.st_size > MAX_VERIFY_BYTES:
            return "oversized", original.st_size, None
        flags = (
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(path, flags), "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or _identity(before) != _identity(
                original
            ):
                return "changed", None, None
            data = stream.read(MAX_VERIFY_BYTES + 1)
            after = os.fstat(stream.fileno())
        if (
            len(data) != before.st_size
            or len(data) > MAX_VERIFY_BYTES
            or _identity(before) != _identity(after)
            or _identity(after) != _identity(path.lstat())
        ):
            return "changed", None, None
        return "snapshot", len(data), data
    except (OSError, ValueError, TypeError):
        return "unavailable_or_invalid", None, None


def inspect_source(path):
    """Observe the pre-cleaning source, not the bytes consumed by the cleaner."""
    state, size, data = bounded_snapshot(path)
    result = {"source_fingerprint_state": state, "source_size_bytes": size}
    if data is not None:
        result["source_sha256"] = hashlib.sha256(data).hexdigest()
    return result


def inspect_output(path):
    """Verify small regular outputs; report unavailable evidence for other files."""
    path = Path(path)
    state, size, data = bounded_snapshot(path)
    if data is None:
        return {"output_verification": state}
    result = {
        "output_sha256": hashlib.sha256(data).hexdigest(),
        "output_size_bytes": size,
        "output_verification": "digest_only",
    }
    try:
        suffix = path.suffix.casefold()
        if suffix in {".csv", ".txt"}:
            reader = csv.reader(
                io.StringIO(data.decode("utf-8-sig")),
                delimiter="\t" if suffix == ".txt" else ",",
                strict=True,
            )
            header = next(reader, None)
            kind = suffix[1:]
            if not header or len(set(header)) != len(header):
                return {**result, "output_verification": f"invalid_{kind}"}
            rows = 0
            for row in reader:
                if len(row) != len(header):
                    return {**result, "output_verification": f"invalid_{kind}"}
                rows += 1
            result.update(
                output_verification=f"{kind}_verified",
                output_rows=rows,
                output_columns=header,
            )
        elif suffix == ".parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                parquet = pq.ParquetFile(pa.BufferReader(data))
                result.update(
                    output_verification="parquet_metadata_verified",
                    output_rows=parquet.metadata.num_rows,
                    output_columns=parquet.schema_arrow.names,
                )
            except ImportError:
                pass
        return result
    except (OSError, ValueError, csv.Error):
        return {**result, "output_verification": "unavailable_or_invalid"}
