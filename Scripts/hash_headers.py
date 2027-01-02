"""Inspect leading hash comments in reviewed repository formats without loading their contents as programs.

================================================================================
Native Hash Comment Header Reader (hash_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Applies the shared file header contract to supported non-Python hash comments.

Core capabilities:
    - Distinguishes reviewed paths from unsafe or unsupported formats.
    - Preserves shell and container directives and reports original byte positions.

Usage:
    - Pass raw bytes and a repository-relative POSIX path to inspect_header.

Outputs:
    - Returns a Header with text, byte offsets and findings. Writes no files.

Notes & conventions:
    - Structural inspection does not validate the program or configuration body.

Execution Modes:
    - Library calls only. The repository path determines the format.

TODOs:
    - No further hash-comment formats are currently scheduled.

Dependencies:
    - Uses the standard library and shared comment inspection in Scripts.python_headers.
"""

import codecs
from pathlib import PurePosixPath
import re

from Scripts.python_headers import Diagnostic, Header, inspect_comments, line_offsets

_REVIEWED = {
    "Scripts/embedded_decisions.tsv",
    "Scripts/embedded_sources.tsv",
    ".env.example",
    ".flake8",
    ".gitattributes",
    ".gitignore",
    "requirements-dashboard.txt",
    "requirements-dev.txt",
    "requirements-demo.in",
    "requirements-demo-tools.in",
}
_YAML = (".yaml", ".yml", ".yaml.example", ".yml.example", ".cff")
_SHELL = (".sh", ".bash")
_DIRECTIVE = re.compile(r"^#[ \t]*(syntax|escape|check)[ \t]*=[ \t]*(.*)$", re.IGNORECASE)


def _docker(name: str) -> bool:
    """Recognize Docker instruction files without matching the strict build context allowlist."""
    return name == "Dockerfile" or name.endswith(".Dockerfile")


def supports(path: str) -> bool:
    """Allow only canonical Git paths with known comment syntax, including two exact TSV inventories."""
    file = PurePosixPath(path)
    if re.match("[a-zA-Z]:", path) or not path.isprintable():
        return False
    if file.is_absolute() or str(file) != path or ".." in file.parts or "\\" in path or "\0" in path:
        return False
    return (
        path in _REVIEWED
        or file.name in {"Makefile", "GNUmakefile"}
        or file.name.endswith((*_SHELL, *_YAML, ".toml", ".mk"))
        or _docker(file.name)
    )


def _directives(lines: list[str], offsets: list[int], name: str) -> Diagnostic | None:
    """Flag displaced shebangs or inactive Docker parser directives before the first instruction."""
    seen: set[str] = set()
    for index, line in enumerate(lines):
        content = line.lstrip(" \t")
        if content and not content.startswith("#"):
            break
        if name.endswith(_SHELL) and content.startswith("#!"):
            if index or not line.startswith("#!") or not line[2:].strip(" \t"):
                return Diagnostic(offsets[index], "expected a shell interpreter on the first line")
        if _docker(name) and (match := _DIRECTIVE.match(content)):
            key = match[1].lower()
            if index != len(seen) or key in seen or not match[2].strip(" \t"):
                return Diagnostic(offsets[index], f"expected one leading Docker {key} directive before comments")
            seen.add(key)
    return None


def inspect_header(source: bytes, path: str) -> Header:
    """Return leading UTF-8 comment evidence or a diagnostic without interpreting the host language.

    Accept LF and CRLF. Preserve the original byte origin after permitted signatures and
    preambles. Stop at the first non-comment statement to exclude recipes and literal data.
    Unsupported paths require separate review before choosing a reader or a digest mapping.
    """
    if not supports(path):
        return Header("", (), (Diagnostic(0, "unsafe path or unsupported inline hash-comment format"),))
    name = PurePosixPath(path).name
    if source.startswith(codecs.BOM_UTF8) and not (name.endswith(_YAML) or _docker(name)):
        return Header("", (), (Diagnostic(0, "unexpected UTF-8 signature for this format"),))
    if bad := re.search(rb"\x00|\r(?!\n)", source):
        return Header("", (), (Diagnostic(bad.start(), "unexpected NUL or bare carriage return"),))
    try:
        text = source.decode("utf-8").removeprefix("\ufeff")
    except UnicodeDecodeError as error:
        return Header("", (), (Diagnostic(error.start, "invalid UTF-8 in hash-comment file"),))
    lines = text.replace("\r\n", "\n").split("\n")
    offsets = line_offsets(source)
    if issue := _directives(lines, offsets, name):
        return Header("", (), (issue,))
    return inspect_comments(lines, offsets, name)
