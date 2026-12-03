"""Independent optional dashboard configuration; never modify training settings."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DashboardConfig:
    """Small validated settings model with safe defaults."""

    hidden_pages: tuple[str, ...] = ()
    theme: str = "auto"
    max_plot_rows: int = 5000


def load_config(path=None):
    """Load an explicitly selected local JSON configuration, not experiment config."""
    path = path or os.environ.get("DDOS_DASHBOARD_CONFIG")
    if not path:
        return DashboardConfig()
    source = Path(path).expanduser()
    with source.open("rb") as stream:
        content = stream.read(65537)
    if len(content) > 65536:
        raise ValueError("Dashboard configuration exceeds 64 KiB")
    data = json.loads(content)
    if not isinstance(data, dict) or set(data) - {
        "hidden_pages",
        "theme",
        "max_plot_rows",
    }:
        raise ValueError("Unknown dashboard configuration fields")
    hidden = data.get("hidden_pages", [])
    theme = data.get("theme", "auto")
    limit = data.get("max_plot_rows", 5000)
    if (
        not isinstance(hidden, list)
        or not all(isinstance(item, str) for item in hidden)
        or theme not in {"auto", "light", "dark"}
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 5000
    ):
        raise ValueError("Invalid dashboard configuration values")
    return DashboardConfig(tuple(hidden), theme, limit)
