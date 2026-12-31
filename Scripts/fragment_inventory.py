"""Inspect generated Python fixture text without evaluating host expressions."""

import ast
from hashlib import sha256
from typing import NamedTuple


class FragmentKey(NamedTuple):
    """Bind a review to the exact host expression, path and UTF-8 start position."""

    path: str
    line: int
    column: int
    digest: str


class Hole(NamedTuple):
    """Record an interpolation as syntax, including its conversion and formatting."""

    expression: str


class Fragment(NamedTuple):
    """Retain adjacent literal content and substitution boundaries in source order."""

    key: FragmentKey
    parts: tuple[str | Hole, ...]


def fragment_at(path: str, host: str, line: int, column: int) -> Fragment:
    """Select a complete string expression by one-based line and zero-based byte column.

    Never select a constant inside an f-string as a separate source. Digest the
    original expression including quote style, comments and physical newlines.
    """
    where = f"{path}:{line}:{column}"
    tree = ast.parse(host, filename=path)
    pieces = {piece for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for piece in node.values}
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Constant, ast.JoinedStr))
        and node not in pieces
        and (node.lineno, node.col_offset) == (line, column)
    ]
    if len(matches) != 1:
        raise ValueError(f"{where}: expected one string expression")
    node = matches[0]
    raw = ast.get_source_segment(host, node)
    if not raw:
        raise ValueError(f"{where}: missing expression bytes")
    key = FragmentKey(path, line, column, sha256(raw.encode()).hexdigest())
    parts: list[str | Hole] = []
    for item in node.values if isinstance(node, ast.JoinedStr) else [node]:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            parts.append(item.value)
        elif isinstance(item, ast.FormattedValue) and item.format_spec is None:
            parts.append(Hole(ast.unparse(item)))
        else:
            raise ValueError(f"{where}: unsupported fragment or format specification")
    return Fragment(key, tuple(parts))
