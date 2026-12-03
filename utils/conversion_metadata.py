"""Capture conversion execution metadata without reading raw output rows again."""

import time
from pathlib import Path

from utils.dashboard_metadata import publish_metadata


def observed_conversion(converter, frame, destination):
    """Record success/failure and input shape; never suppress a conversion error."""
    path = Path(destination)
    start = time.perf_counter()
    status = "failed"
    try:
        converter(frame, destination)
        status = "success"
    finally:
        try:
            event = {
                "format": path.suffix.lstrip("."),
                "destination": path.name,
                "status": status,
                "elapsed_time_s": time.perf_counter() - start,
                "input_rows_after_cleaning": int(frame.shape[0]),
                "input_columns_after_cleaning": int(frame.shape[1]),
                "output_size_bytes": path.stat().st_size
                if status == "success"
                else None,
            }
            if not publish_metadata(
                path.with_name(path.name + ".conversion_meta.json"),
                {"schema_version": 1, "conversion_events": [event]},
            ):
                print("[DASHBOARD] Conversion metadata could not be written.")
        except (OSError, ValueError, TypeError, AttributeError):
            print("[DASHBOARD] Conversion metadata unavailable.")
