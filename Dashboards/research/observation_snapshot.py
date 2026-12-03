"""Read complete, explicitly bounded observation snapshots for matched analyses."""

from functools import lru_cache
from pathlib import Path
import json

import pandas as pd

from Dashboards.provenance import verified_member
from Dashboards.readers import parse_artifact_table
from Dashboards.research.identity import canonical_observations

MAX_OBSERVATIONS = 150_000
CACHE_BYTES = 8 * 1024**2


def _canonical_bytes(content, relative):
    table = parse_artifact_table(content, relative, max_rows=MAX_OBSERVATIONS)
    if table.truncated:
        raise ValueError("Observation report exceeds the complete analysis row budget")
    frame = pd.DataFrame(table.rows, columns=table.columns)
    rows = canonical_observations(frame)
    if len(rows) != len(frame):
        raise ValueError("No unambiguous canonical observation set")
    return json.dumps({"columns": list(frame.columns), "rows": rows}, allow_nan=False)


@lru_cache(maxsize=2)
def _cached_canonical_bytes(content, relative):
    return _canonical_bytes(content, relative)


def complete_observation_frame(content, relative):
    """Return a fresh frame; cache only small, exact immutable verified bytes."""
    parsed = (
        _cached_canonical_bytes if len(content) <= CACHE_BYTES else _canonical_bytes
    )(content, relative)
    document = json.loads(parsed)
    return pd.DataFrame(document["rows"], columns=document["columns"])


def verified_observation_frame(root, relative):
    """Verify producer manifest before any cache access."""
    parts = Path(relative).parts
    index = next(i for i, part in enumerate(parts) if part.casefold() == "statistics")
    manifest = Path(*parts[: index + 1], "Manifest.csv").as_posix()
    return complete_observation_frame(
        verified_member(root, manifest, relative), relative
    )
