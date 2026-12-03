"""Decode legacy GA lists without interpreting arbitrary Python expressions."""

from Dashboards.research.structured import payload


def selected_names(value, *, legacy=False):
    """Return explicit feature names; legacy unquoted GA lists are lossy by design."""
    decoded = payload(value)
    if decoded is None and legacy and isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            parts = [part.strip() for part in value[1:-1].split(",")]
            if all(part and not any(c in part for c in "[]{}\"'") for part in parts):
                decoded = parts
    if (
        isinstance(decoded, list)
        and decoded
        and all(isinstance(item, str) and item.strip() for item in decoded)
    ):
        return set(decoded)
    return None
