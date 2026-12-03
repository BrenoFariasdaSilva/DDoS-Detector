"""Normalize only known producer-specific numerical fields."""

import re

import pandas as pd

DESCRIPTOR_COUNTS = frozenset(
    {"Number of Samples", "Number of Features", "Number of Labels"}
)


def normalize_frame(frame: pd.DataFrame, producer: str) -> pd.DataFrame:
    """Preserve original labels and convert unambiguous grouped integer counts."""
    result = frame.copy()
    if producer == "descriptor":
        for column in DESCRIPTOR_COUNTS.intersection(result.columns):
            result[column] = result[column].map(
                lambda value: (
                    value.replace(",", "")
                    if isinstance(value, str)
                    and re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+", value)
                    else value
                )
            )
    return result


def numeric_series(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Discover finite numeric observations without imputing blanks."""
    output = {}
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values.replace([float("inf"), float("-inf")], float("nan"))
        if values.notna().any():
            output[str(column)] = values
    return output
