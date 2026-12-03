"""Read explicit conversion manifests without opening raw datasets."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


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
    result = [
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
    if {"output_rows", "input_rows_after_cleaning", "output_verification"}.issubset(
        data.columns
    ):
        checked = data[
            data.output_verification.isin(
                ["csv_verified", "txt_verified", "parquet_metadata_verified"]
            )
        ].copy()
        if not checked.empty:
            checked["row_delta_after_cleaning"] = pd.to_numeric(
                checked.output_rows
            ) - pd.to_numeric(checked.input_rows_after_cleaning)
            result.append(
                Analysis(
                    "Verified conversion row preservation",
                    checked,
                    "format",
                    "row_delta_after_cleaning",
                    "scatter",
                    note="Compares output rows to cleaned input, not raw source rows. Parquet row counts come from file metadata.",
                )
            )
    if "output_verification" in data:
        result.append(
            Analysis(
                "Conversion output verification coverage",
                data.groupby("output_verification")
                .size()
                .rename("events")
                .reset_index(),
                "output_verification",
                "events",
            )
        )
    if {"source_size_bytes", "output_size_bytes"}.issubset(data.columns):
        size = data.copy()
        for column in ("source_size_bytes", "output_size_bytes"):
            size[column] = size[column].map(lambda value: metric_number(column, value))
        size = size[(size.source_size_bytes > 0) & (size.output_size_bytes >= 0)].copy()
        if not size.empty:
            size["output_to_source_byte_ratio"] = (
                size.output_size_bytes / size.source_size_bytes
            )
            result.append(
                Analysis(
                    "Output to pre-cleaning source byte ratio",
                    size,
                    "format",
                    "output_to_source_byte_ratio",
                    "box",
                    note="Observed byte-size ratio, not lossless compression or proof that source bytes were unchanged during cleaning.",
                )
            )
    if "source_fingerprint_state" in data:
        result.append(
            Analysis(
                "Source fingerprint coverage",
                data.groupby("source_fingerprint_state")
                .size()
                .rename("events")
                .reset_index(),
                "source_fingerprint_state",
                "events",
            )
        )
    return result
