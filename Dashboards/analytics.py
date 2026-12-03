"""Shared descriptive analytics for explicitly selected observations."""

import csv
import io
import math
from collections.abc import Iterable
from statistics import fmean, stdev


def finite_number(value: object) -> float | None:
    """Convert valid finite numeric observations."""
    if isinstance(value, bool):
        return None

    try:
        number = float(str(value))
    except (ValueError, TypeError):
        return None

    return number if math.isfinite(number) else None


def summarize(values: Iterable[object]) -> dict:
    """Summarize valid observations without imputing missing values."""
    observed = list(values)

    valid = [
        number for value in observed if (number := finite_number(value)) is not None
    ]

    return {
        "observations": len(observed),
        "valid": len(valid),
        "missing": len(observed) - len(valid),
        "mean": fmean(valid) if valid else None,
        "std": stdev(valid) if len(valid) > 1 else None,
        "min": min(valid) if valid else None,
        "max": max(valid) if valid else None,
    }


def spreadsheet_safe(value: object) -> object:
    """Neutralize spreadsheet formula prefixes in exported text."""
    if isinstance(value, str):
        stripped = value.lstrip()

        if stripped.startswith(("=", "+", "-", "@")):
            return "'" + value

        if value.startswith(("\t", "\r", "\n")):
            return "'" + value

    return value


def export_csv(
    columns: Iterable[str],
    rows: Iterable[Iterable[object]],
) -> bytes:
    """Export a spreadsheet-safe representation of the selected rows."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)

    writer.writerow(spreadsheet_safe(value) for value in columns)

    for row in rows:
        writer.writerow(spreadsheet_safe(value) for value in row)

    return output.getvalue().encode("utf-8-sig")
