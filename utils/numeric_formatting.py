"""Shared reporting-only numerical formatting."""

from __future__ import annotations

import math
from typing import Any


def truncate_value(value: Any) -> str | None:
    """Truncate toward zero at four decimals; return None on failure."""
    try:
        if value is None:
            return None
        v = float(value)
        truncated = math.trunc(v * 10000) / 10000.0
        return f"{truncated:.4f}"
    except Exception:
        return None
