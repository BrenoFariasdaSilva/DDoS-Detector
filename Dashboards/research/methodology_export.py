"""In-memory, reproducible exports for the four methodology tables."""

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import PurePosixPath

from Dashboards.analytics import export_csv
from utils.stacking.statistics_analysis import METRICS

TABLES = ("matched_comparison", "best_f1", "best_accuracy", "best_combined")
MAX_TABLE_BYTES = 32 * 1024**2
MAX_BUNDLE_BYTES = 64 * 1024**2


def four_table_zip(
    tables,
    *,
    source: str,
    source_kind: str,
    scope: dict,
    weight: float,
    verification: str,
    source_digests: dict[str, str] | None = None,
) -> bytes:
    """Export complete tables and a machine-readable analysis manifest on demand."""
    path = PurePosixPath(source)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Source must be relative to the selected results root")
    if set(tables) != set(TABLES):
        raise ValueError("All four analytical tables are required")
    if source_kind not in {"export", "cache"} or not 0 <= weight <= 1:
        raise ValueError("Invalid source type or score weight")
    if not verification:
        raise ValueError("Source verification state is required")
    members = {}
    for name in TABLES:
        frame = tables[name]
        content = export_csv(frame.columns, frame.itertuples(index=False, name=None))
        if len(content) > MAX_TABLE_BYTES:
            raise ValueError(f"{name} exceeds the complete export byte budget")
        members[f"{name}.csv"] = content
    if sum(map(len, members.values())) > MAX_BUNDLE_BYTES:
        raise ValueError("Four-table export exceeds the bundle byte budget")
    manifest = {
        "analysis_schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "relative_path": source,
            "kind": source_kind,
            "verification": verification,
            "sha256": source_digests or {},
        },
        "scope": scope,
        "combined_score": {"formula": "w * weighted_f1_score + (1 - w) * accuracy", "w": weight},
        "delta_orientation": "candidate minus baseline",
        "delta_pp_formula": "100 * (candidate - baseline)",
        "metric_units": {metric: "seconds" if metric.endswith("_s") else "fraction" for metric in METRICS},
        "row_counts": {name: len(tables[name]) for name in TABLES},
        "csv_representation": "spreadsheet-safe, complete analytical rows",
        "display_sampling": "No analytical table rows are sampled in this bundle",
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in members.items()},
    }
    members["manifest.json"] = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, content in members.items():
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, content)
    return output.getvalue()
