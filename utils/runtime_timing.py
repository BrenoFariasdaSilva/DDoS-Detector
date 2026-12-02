"""Shared duration conversion and São Paulo ETA formatting."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any


def to_seconds(obj: Any) -> float | None:
    """Convert numeric, timedelta-like or datetime-like values to seconds."""
    if obj is None:
        return None
    if isinstance(obj, (int, float)):
        return float(obj)
    if hasattr(obj, "total_seconds"):
        try:
            return float(obj.total_seconds())
        except Exception:
            pass
    if hasattr(obj, "timestamp"):
        try:
            return float(obj.timestamp())
        except Exception:
            pass
    return None


def calculate_execution_time(
    start_time: Any,
    finish_time: Any = None,
    *,
    convert: Callable[[Any], float | None] = to_seconds,
) -> str:
    """Format a duration, preserving legacy fallbacks and truncation."""
    if finish_time is None:
        total_seconds = convert(start_time)
        if total_seconds is None:
            try:
                total_seconds = float(start_time)
            except Exception:
                total_seconds = 0.0
    else:
        st = convert(start_time)
        ft = convert(finish_time)
        if st is not None and ft is not None:
            total_seconds = ft - st
        else:
            try:
                delta = finish_time - start_time
                total_seconds = float(delta.total_seconds())
            except Exception:
                try:
                    total_seconds = float(finish_time) - float(start_time)
                except Exception:
                    total_seconds = 0.0
    if total_seconds is None:
        total_seconds = 0.0
    if total_seconds < 0:
        total_seconds = abs(total_seconds)
    days = int(total_seconds // 86400)
    hours = int((total_seconds % 86400) // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    if days > 0:
        return f"{days}d {hours}h {minutes}m {seconds}s"
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_estimated_finish_time_suffix(
    eta_seconds: float | None,
    *,
    datetime_module: Any,
    zone_info: Callable[[str], Any],
    timezone_name: str,
) -> str:
    """Return the historical ETA suffix or an empty string for invalid ETA."""
    try:
        if (
            eta_seconds is None
            or not math.isfinite(float(eta_seconds))
            or float(eta_seconds) < 0
        ):
            return ""
        finish_time = datetime_module.datetime.now(
            zone_info(timezone_name)
        ) + datetime_module.timedelta(seconds=float(eta_seconds))
        return f" | Estimated Finish Time: {finish_time.strftime('%Hh:%Mm-%d/%m/%Y')}"
    except Exception:
        return ""
