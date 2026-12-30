"""Locate fenced examples in repository Markdown without rendering or running them."""

import re
from typing import NamedTuple


class Fence(NamedTuple):
    """Retain a fence's opening line, indentation and deindented example text."""

    path: str
    ordinal: int
    line: int
    indent: int
    language: str
    source: str
    columns: tuple[int, ...]

    def position(self, offset: int) -> tuple[int, int]:
        """Translate a UTF-8 byte offset into a one-based line and zero-based byte column."""
        data = self.source.encode()
        if not 0 <= offset < len(data):
            raise ValueError(f"{self.path}:{self.line}: unmapped byte offset {offset}")
        row = data.count(b"\n", 0, offset)
        start = data.rfind(b"\n", 0, offset) + 1
        return self.line + row + 1, self.columns[row] + offset - start


_OPEN = re.compile(r"( *)(`{3,}|~{3,})(.*)")
_PREFIXED = re.compile(r"[ \t]*(?:(?:>|(?:[-+*]|[0-9]{1,9}[.)])[ \t])[ \t]*)*(?:`{3}|~{3})")
_LANGUAGES = {
    "",
    "bash",
    "bibtex",
    "dotenv",
    "javascript",
    "js",
    "json",
    "powershell",
    "py",
    "python",
    "python3",
    "sh",
    "shell",
    "text",
    "yaml",
    "yml",
}


def markdown_fences(path: str, source: str) -> list[Fence]:
    """Collect space-indented examples in file order, including data and unlabeled fences.

    Accept list continuations with their full space indentation. A closing delimiter
    must use the opener character at least as many times on an otherwise blank line.
    """
    fences: list[Fence] = []
    lines = enumerate(source.split("\n"), 1)
    for line, raw in lines:
        opening = _OPEN.fullmatch(raw.removesuffix("\r"))
        if not opening:
            if _PREFIXED.match(raw):
                raise ValueError(f"{path}:{line}: unsupported fence prefix")
            continue
        spaces, marker, info = opening.groups()
        where = f"{path}:{line}"
        language = info.strip().lower()
        if language not in _LANGUAGES:
            raise ValueError(f"{where}: unsupported fence label {info.strip()!r}")
        body = []
        columns = []
        for _, content in lines:
            token = content.strip(" \t\r")
            if token.startswith(marker) and not token.strip(marker[0]):
                break
            removed = min(len(spaces), len(content) - len(content.lstrip(" ")))
            columns.append(removed)
            body.append(content[removed:] + "\n")
        else:
            raise ValueError(f"{where}: unclosed fence")
        fences.append(Fence(path, len(fences) + 1, line, len(spaces), language, "".join(body), tuple(columns)))
    return fences
