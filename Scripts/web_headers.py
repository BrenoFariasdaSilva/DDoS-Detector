"""Locate leading documentation and web source headers without evaluating markup, styles or scripts.

================================================================================
Web Source Header Reader (web_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Locates native header comments in Markdown, HTML, JavaScript and CSS files.

Core capabilities:
    - Distinguishes preambles and leading comments from ordinary document content.
    - Preserves byte positions for diagnostics and rejects protected paths.

Usage:
    - Pass unmodified source bytes and a repository-relative path to inspect_header.

Outputs:
    - Returns a Header with text, byte offsets and findings. Performs no file I/O.

Notes & conventions:
    - The reader checks header structure without certifying the rest of the document.

Execution Modes:
    - Library only. The filename extension selects the comment syntax.

TODOs:
    - No additional web formats are currently scheduled.

Dependencies:
    - Uses Python standard library modules and shared checks from Scripts.python_headers.
"""

from pathlib import PurePosixPath
import re

from Scripts.python_headers import Diagnostic, Header, inspect_blocks, line_offsets

_PROTECTED = {"docs/architecture/experimental-path/index.html"}
_FOREIGN = {"vendor", "vendored", "third_party", "third-party", "node_modules"}
_DOCTYPE = re.compile(r"<!doctype[ \t]+html[ \t]*>", re.IGNORECASE)
_DIRECTIVE = re.compile(r"""(["'])use (strict|client|server)\1;?""")


def supports(path: str) -> bool:
    """Allow canonical first-party web paths outside generated and third-party trees."""
    file = PurePosixPath(path)
    if not path.isprintable() or "\\" in path or re.match("[a-zA-Z]:", path):
        return False
    return (
        not file.is_absolute()
        and str(file) == path
        and ".." not in file.parts
        and file.suffix in {".md", ".html", ".js", ".css"}
        and path not in _PROTECTED
        and _FOREIGN.isdisjoint(part.casefold() for part in file.parts[:-1])
    )


def _failure(offset: int, message: str) -> Header:
    """Return a blocking diagnostic anchored at the first byte of the rejected input or line."""
    return Header("", (), (Diagnostic(offset, message),))


def _preamble(lines: list[str], kind: str) -> int:
    """Return the first line after initial directives or minus one for ambiguous or unclosed front matter."""
    first = lines[0]
    if kind == ".md" and first in {"---", "+++"}:
        closing = {"---", "..."} if first == "---" else {"+++"}
        for index in range(1, len(lines)):
            if lines[index] in closing:
                return index + 1
            if re.match(r" {0,3}(?:`{3}|~{3})", lines[index]):
                return -1
        return -1
    if kind == ".css" and re.fullmatch(r'@charset "utf-8";', first, re.IGNORECASE):
        return 1
    if kind == ".js" and first.startswith("#!") and first[2:].strip(" \t"):
        return 1
    return 0


def _end(lines: list[str], start: int, markup: bool) -> int:
    """Find one closed native comment without crossing nested openers, malformed endings or trailing content."""
    opening, closing = ("<!--", "-->") if markup else ("/*", "*/")
    for index in range(start, len(lines)):
        line = lines[index]
        if index == start:
            line = line.lstrip(" \t")[len(opening) :]
            if markup and line.startswith((">", "->")):
                return -1
        body, end, tail = line.partition(closing)
        if opening in line or (markup and "--!>" in body):
            return -1
        if end:
            return index if not tail.strip(" \t") else -1
    return -1


def _body(lines: list[str], offsets: list[int], start: int, end: int, markup: bool) -> tuple[list[str], list[int]]:
    """Keep content on both delimiter lines, removing only native wrappers and uniform JSDoc prefixes."""
    body = lines[start + 1 : end]
    positions = offsets[start + 1 : end]
    if not markup and all(item == " *" or item.startswith(" * ") for item in body):
        positions = [pos + min(len(item), 3) for item, pos in zip(body, positions)]
        body = [item[3:] for item in body]
    opening, closing = ("<!--", "-->") if markup else ("/*", "*/")
    first = lines[start].partition(opening)[2].removeprefix(" ")
    if first.strip(" \t") and (markup or first not in {"*", "!"}):
        body.insert(0, first)
        positions.insert(0, offsets[start] + len(lines[start]) - len(first))
    last = lines[end].partition(closing)[0].removesuffix(" ")
    if last.strip(" \t"):
        body.append(last)
        positions.append(offsets[end])
    return body, positions


def _scan(lines: list[str], offsets: list[int], kind: str, name: str) -> Header:
    """Collect whole leading comments only, keeping code fences, quoted strings and nested markup opaque."""
    index = _preamble(lines, kind)
    if index < 0:
        return _failure(offsets[0], "unclosed or ambiguous front matter")
    markup = kind in {".md", ".html"}
    blocks: list[tuple[list[str], list[int]]] = []
    doctype = False
    while index < len(lines):
        line = lines[index].strip(" \t")
        if not line:
            index += 1
            continue
        if kind == ".html" and line.lower().startswith("<!doctype"):
            if doctype or blocks or not _DOCTYPE.fullmatch(line):
                return _failure(offsets[index], "place one HTML doctype before the header")
            doctype = True
        elif kind == ".js" and _DIRECTIVE.fullmatch(line):
            pass
        elif (kind == ".css" and line.lower().startswith("@charset")) or (kind == ".js" and line.startswith("#!")):
            return _failure(offsets[index], "invalid or misplaced first-line directive")
        elif kind == ".js" and line.startswith("//"):
            body, positions = [], []
            while index < len(lines) and lines[index].lstrip(" \t").startswith("//"):
                content = lines[index].partition("//")[2].removeprefix(" ")
                body.append(content)
                positions.append(offsets[index] + len(lines[index]) - len(content))
                index += 1
            blocks.append((body, positions))
            continue
        elif line.startswith("-->" if markup else "*/"):
            return _failure(offsets[index], "unexpected closing comment delimiter")
        elif line.startswith("<!--" if markup else "/*"):
            if kind == ".md" and (lines[index].startswith("    ") or "\t" in lines[index].split("<", 1)[0]):
                break
            end = _end(lines, index, markup)
            if end < 0:
                return _failure(offsets[index], "malformed leading comment")
            if end > index:
                blocks.append(_body(lines, offsets, index, end, markup))
            index = end
        else:
            break
        index += 1
    return inspect_blocks(blocks, name)


def inspect_header(source: bytes, path: str) -> Header:
    """Inspect UTF-8 bytes under a repository-relative path, returning findings instead of parsing host content."""
    if not supports(path):
        return _failure(0, "unsupported or protected web source")
    if b"\x00" in source:
        return _failure(source.index(b"\x00"), "NUL byte in web source")
    try:
        text = source.decode("utf-8").removeprefix("\ufeff")
    except UnicodeDecodeError as error:
        return _failure(error.start, "invalid UTF-8 web source")
    file = PurePosixPath(path)
    if file.suffix == ".js" and (separator := re.search(rb"\xe2\x80[\xa8\xa9]", source)):
        return _failure(separator.start(), "unsupported JavaScript line separator")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return _scan(lines, line_offsets(source), file.suffix, file.name)
