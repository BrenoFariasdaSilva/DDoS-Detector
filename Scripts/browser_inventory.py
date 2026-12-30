"""Locate static browser programs in reviewed Python check modules."""

import ast
import io
import tokenize
from typing import NamedTuple


class Literal(NamedTuple):
    """Map every decoded UTF-8 byte to its host line and zero-based UTF-8 column."""

    source: str
    positions: tuple[tuple[int, int], ...]


def _literal(path: str, source: str, node: ast.expr) -> Literal:
    """Recover unchanged bytes and simple escapes across adjacent Python string tokens."""
    where = f"{path}:{node.lineno}:{node.col_offset}"
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ValueError(f"{where}: dynamic browser input")
    segment = ast.get_source_segment(source, node)
    if not segment or not node.value.strip():
        raise ValueError(f"{where}: missing browser source")
    # An implicit concatenation can cross lines inside the call parentheses.
    stream = io.StringIO("(" + segment + ")")
    lines = stream.getvalue().split("\n")
    positions = []
    for token in tokenize.generate_tokens(stream.readline):
        if token.type != tokenize.STRING:
            continue
        row, index = token.start
        column = len(lines[row - 1][:index].encode()) + (node.col_offset - 1 if row == 1 else 0)
        text = token.string
        prefix = text[:1].lower() in {"r", "u"}
        raw = text[:1].lower() == "r"
        quoted = text[int(prefix) :]
        width = 3 if quoted.startswith(('"' * 3, "'" * 3)) else 1
        column += int(prefix) + width
        body = iter(quoted[width:-width])
        for char in body:
            if char == '\\' and not raw:
                escaped = next(body, "")
                if escaped not in {"n", "r", "t", "'", '"', '\\'}:
                    raise ValueError(f"{where}: unsupported string escape")
                positions.append((node.lineno + row - 1, column))
                column += 2
            else:
                for _ in char.encode():
                    positions.append((node.lineno + row - 1, column))
                    column += 1
                if char == "\n":
                    row += 1
                    column = 0
    if len(positions) != len(node.value.encode()):
        raise ValueError(f"{where}: incomplete string mapping")
    return Literal(node.value, tuple(positions))
