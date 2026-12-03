"""Read explicit conversion manifests without opening raw datasets."""

import pandas as pd

from results_dashboard.research.contracts import Analysis


def conversion_analyses(frame, raw=None):
    """Expose recorded conversion events; do not assume file existence proves conversion."""
    if (
        isinstance(raw, dict)
        and raw.get("schema_version") == 1
        and isinstance(raw.get("conversion_events"), list)
    ):
        rows = raw["conversion_events"]
        if rows and all(
            isinstance(row, dict)
            and {"format", "status", "elapsed_time_s"}.issubset(row)
            for row in rows
        ):
            frame = pd.DataFrame(rows)
    if not {"format", "status", "elapsed_time_s"}.issubset(frame.columns):
        return []
    data = frame.copy()
    data["elapsed_time_s"] = pd.to_numeric(data.elapsed_time_s, errors="coerce")
    counts = (
        data.groupby(["format", "status"]).size().reset_index(name="recorded_events")
    )
    return [
        Analysis(
            "Conversion event outcomes",
            counts,
            "format",
            "recorded_events",
            color="status",
        ),
        Analysis("Conversion durations", data, "format", "elapsed_time_s", "box"),
        Analysis("Recorded conversion metadata", data),
    ]
