"""Decode producer JSON fields without executable deserialization."""

import json
from collections.abc import Mapping


def payload(value):
    """Return only JSON-compatible structured values; unsupported text stays unknown."""
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return None
    return None


def scalar_fields(value: Mapping, prefix: str = "", depth: int = 0) -> dict[str, str | int | float | bool | None]:
    """Flatten nested scalar report fields, retaining field paths."""
    result: dict[str, str | int | float | bool | None] = {}
    if depth >= 12:
        return result
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            result.update(scalar_fields(item, name, depth + 1))
        elif item is None or isinstance(item, (str, int, float, bool)):
            result[name] = item
        elif isinstance(item, list):
            result[name] = json.dumps(item, ensure_ascii=False)
    return result
