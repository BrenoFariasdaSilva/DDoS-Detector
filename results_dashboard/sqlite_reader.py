"""Bounded read-only access to the producer GA fitness database."""

import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from results_dashboard.readers import ArtifactError, safe_path


def read_fitness(root: Path, relative: str, limit: int = 50000):
    """Read the known fitness table, never migrate, checkpoint, or deserialize pickle."""
    path = safe_path(root, relative)
    if not path.is_file() or limit < 1 or limit > 50000:
        raise ArtifactError("Invalid fitness database or row limit")
    if any(
        Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
    ):
        raise ArtifactError(
            "Active journal/WAL present; retry after the producer commits"
        )
    deadline = time.monotonic() + 2
    result = []
    try:
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.2)
        ) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            if connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                raise ArtifactError(
                    "WAL databases require a separately provided immutable snapshot"
                )
            connection.set_progress_handler(
                lambda: int(time.monotonic() > deadline), 1000
            )
            for mask, text in connection.execute(
                "SELECT mask, metrics FROM fitness ORDER BY mask LIMIT ?", (limit + 1,)
            ):
                metrics = json.loads(text)
                if (
                    not isinstance(mask, str)
                    or not mask
                    or set(mask) - {"0", "1"}
                    or not isinstance(metrics, list)
                    or len(metrics) != 13
                    or metrics[-1] != mask.count("1")
                    or not all(
                        isinstance(value, (int, float)) and math.isfinite(value)
                        for value in metrics
                    )
                ):
                    raise ArtifactError("Invalid persisted fitness row")
                result.append(
                    {"mask": mask, "selected_count": mask.count("1"), "metrics": text}
                )
    except (sqlite3.Error, TypeError, ValueError) as error:
        raise ArtifactError(f"Fitness database could not be read: {error}") from error
    return result[:limit], len(result) > limit
