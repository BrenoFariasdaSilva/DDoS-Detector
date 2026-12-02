"""Shared column-name detection with explicit matching policies."""

from collections.abc import Iterable
from typing import Any

DEFAULT_LABEL_CANDIDATES = ("label", "class", "target", "y", "category")


def detect_label(columns: Iterable[str], candidates: Any = DEFAULT_LABEL_CANDIDATES, *, missing: Any = None) -> Any:
    """Prefer exact matches in input order, then target/label substrings.

    Do not normalize whitespace, materialize iterators, or reorder candidates.
    Callers retain their existing missing-value and exception policies.
    """
    for col in columns:
        if col.lower() in candidates:
            return col
    for col in columns:
        if "target" in col.lower() or "label" in col.lower():
            return col
    return missing
