"""Bounded observational checks of completed conversion output files."""

import csv
import hashlib
import os
import stat
from pathlib import Path

MAX_VERIFY_BYTES = 32 * 1024**2


def inspect_output(path):
    """Verify small regular outputs; report unavailable evidence for other files."""
    path = Path(path)
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return {"output_verification": "not_regular"}
        if info.st_size > MAX_VERIFY_BYTES:
            return {"output_verification": "oversized"}
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > MAX_VERIFY_BYTES or not stat.S_ISREG(before.st_mode):
                return {"output_verification": "oversized_or_not_regular"}
            data = stream.read(MAX_VERIFY_BYTES + 1)
            after = os.fstat(stream.fileno())
        if len(data) > MAX_VERIFY_BYTES or (
            before.st_size,
            before.st_mtime_ns,
            before.st_ino,
        ) != (after.st_size, after.st_mtime_ns, after.st_ino):
            return {"output_verification": "changed"}
        digest.update(data)
        result = {
            "output_sha256": digest.hexdigest(),
            "output_verification": "digest_only",
        }
        if path.suffix.casefold() == ".csv":
            import io

            reader = csv.reader(io.StringIO(data.decode("utf-8-sig")), strict=True)
            header = next(reader, None)
            if not header or len(set(header)) != len(header):
                return {**result, "output_verification": "invalid_csv"}
            rows = 0
            for row in reader:
                if len(row) != len(header):
                    return {**result, "output_verification": "invalid_csv"}
                rows += 1
            result.update(
                output_verification="csv_verified",
                output_rows=rows,
                output_columns=header,
            )
        elif path.suffix.casefold() == ".parquet":
            try:
                import pyarrow.parquet as pq
                import pyarrow as pa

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
        return {"output_verification": "unavailable_or_invalid"}
