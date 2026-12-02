"""Decode legacy feature-list payloads with explicit caller error policies."""

import ast
import json
from collections.abc import Callable
from typing import Any


def decode_feature_payload(
    value: Any,
    *,
    permissive: bool = False,
    json_loads: Callable[[str], Any] = json.loads,
    literal_loads: Callable[[str], Any] = ast.literal_eval,
) -> Any:
    """Decode at most two serialized layers without evaluating arbitrary code.

    Strict HPO preserves decoding errors and whitespace. Legacy stacking trims
    the first layer, maps empty strings to an empty list and retains unparsed
    feature-name strings. The caller remains responsible for schema validation.
    """
    if permissive and isinstance(value, str):
        value = value.strip()
    for _ in range(2):
        if not isinstance(value, str):
            break
        if permissive and value == "":
            return []
        if not permissive:
            try:
                value = json_loads(value)
            except json.JSONDecodeError:
                value = literal_loads(value)
            continue
        try:
            value = json_loads(value)
            continue
        except Exception:
            pass
        try:
            value = literal_loads(value)
        except Exception:
            break
    return value
