"""Shared feature-name normalization, with no model or dataset side effects."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


def sanitize_feature_names(columns: Iterable[Any], *, scalar_string: bool = False) -> list[str]:
    """Replace historical forbidden characters and collapse edge/repeated underscores.

    Only stacking historically treats a single string as one column. Other
    callers retain iterable semantics, including iteration over a string.
    Collisions and empty names are deliberately not resolved here.
    """
    if scalar_string and isinstance(columns, str):
        columns = [columns]
    sanitized = []
    for column in columns:
        clean = re.sub(r'[{}\[\]:,"\\]', "_", str(column))
        clean = re.sub(r"_+", "_", clean)
        sanitized.append(clean.strip("_"))
    return sanitized
