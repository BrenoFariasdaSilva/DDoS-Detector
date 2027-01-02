"""Locate Python file headers in source bytes without running the inspected code.

================================================================================
Python Header Reader (python_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Finds an inline header in a module docstring or adjacent comment block.

Core capabilities:
    - Verifies Python syntax and distinguishes documentation from other literals.
    - Maps structural diagnostics to byte positions in the original source.

Usage:
    - Call inspect_header with file bytes and the exact repository basename.
    - Other readers use inspect_comments for prevalidated hash-comment formats.

Outputs:
    - Returns header text, source offsets and diagnostics without file writes.

Notes & conventions:
    - The caller supplies unmodified bytes. Attribution requires independent review.

Execution Modes:
    - Static inspection only. No application or command line entry point.

TODOs:
    - No outstanding changes are scheduled for the Python reader.

Dependencies:
    - Uses the Python standard library and Scripts.file_header.
"""

import ast
import codecs
import codeop
import io
import re
import tokenize
from typing import NamedTuple

from Scripts.file_header import validate_header


class Diagnostic(NamedTuple):
    """Identify a problem at a zero-based source byte offset, using zero for file-wide errors."""

    offset: int
    message: str


class Header(NamedTuple):
    """Pair LF-separated header text with each line's original content offset and any findings."""

    text: str
    offsets: tuple[int, ...]
    issues: tuple[Diagnostic, ...]


def _check(lines: list[str], offsets: list[int], filename: str) -> Header:
    """Translate one-based validator line numbers to original bytes, anchoring global findings at the rule."""
    text = "\n".join(lines)
    issues = []
    for message in validate_header(text, filename):
        match = re.match(r"line (\d+): ", message)
        row = min(int(match[1]), len(offsets)) - 1 if match else 0
        issues.append(Diagnostic(offsets[row], message))
    return Header(text, tuple(offsets), tuple(issues))


def line_offsets(source: bytes) -> list[int]:
    """Index LF, CRLF or CR lines by original byte position, skipping an initial UTF-8 signature."""
    offsets = [len(codecs.BOM_UTF8) if source.startswith(codecs.BOM_UTF8) else 0]
    offsets.extend(match.end() for match in re.finditer(rb"\r\n?|\n", source))
    return offsets


def _positions(source: bytes) -> tuple[str, str, list[int]]:
    """Decode common Python source encodings and index physical lines before normalizing newlines."""
    # Validate before detect_encoding strips the signature and loses the original byte origin.
    if source.startswith(codecs.BOM_UTF8):
        source.decode("utf-8")
    try:
        normalized = source.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        encoding, _ = tokenize.detect_encoding(io.BytesIO(normalized).readline)
    except SyntaxError as error:
        if isinstance(error.__context__, UnicodeDecodeError):
            source.decode("utf-8")  # Recover the absolute byte offset hidden by the tokenizer.
        raise
    codec = codecs.lookup(encoding).name
    if codec not in {"ascii", "utf-8", "utf-8-sig", "iso8859-1", "cp1252"}:
        raise ValueError(f"unsupported Python source encoding {encoding}")
    text = source.decode(codec)
    return text.replace("\r\n", "\n").replace("\r", "\n"), codec.removesuffix("-sig"), line_offsets(source)


def _frames(lines: list[str]) -> list[int]:
    """Find at most two nonoverlapping frames with a filename or attribution, skipping license dividers."""
    starts: list[int] = []
    for index in range(len(lines) - 2):
        if starts and index < starts[0] + 3:
            continue
        if not re.fullmatch("=+", lines[index]) or not re.fullmatch("=+", lines[index + 2]):
            continue
        title = lines[index + 1]
        author = index + 3 < len(lines) and lines[index + 3].startswith("Author")
        if ("(" in title and title.endswith(")")) or author:
            starts.append(index)
            if len(starts) == 2:
                break
    return starts


def _comments(
    lines: list[str], offsets: list[int], start: int, filename: str, *, blanks: str = " \t\f"
) -> list[Header]:
    """Read leading comments, skipping lines made of host blanks including form feed for Python only."""
    result: list[Header] = []
    while start < len(lines):
        if not lines[start].strip(blanks):
            start += 1
            continue
        if not lines[start].startswith("#"):
            break
        body, positions = [], []
        while start < len(lines) and lines[start].startswith("#"):
            content = lines[start][1:].removeprefix(" ")
            body.append(content)
            positions.append(offsets[start] + len(lines[start]) - len(content))
            start += 1
        for index in _frames(body):
            result.append(_check(body[index:], positions[index:], filename))
            if len(result) == 2:
                return result
    return result


def _unique(candidates: list[Header], kind: str) -> Header:
    """Require a single native header and identify the second candidate when evidence conflicts."""
    if not candidates:
        return Header("", (), (Diagnostic(0, f"missing {kind} file header"),))
    if len(candidates) > 1:
        duplicate = candidates[1]
        position = duplicate.offsets[0] if duplicate.offsets else duplicate.issues[0].offset
        return Header("", (), (Diagnostic(position, f"duplicate {kind} file header"),))
    return candidates[0]


def inspect_comments(lines: list[str], offsets: list[int], filename: str) -> Header:
    """Inspect leading hash comments in decoded lines paired with original byte offsets after any preamble."""
    if len(lines) != len(offsets):
        raise ValueError("expected one byte offset per physical line")
    return _unique(_comments(lines, offsets, 0, filename, blanks=" \t"), "hash-comment")


def _docstring(text: str, expr: ast.Expr, doc: str, offsets: list[int], filename: str) -> list[Header]:
    """Accept literal header lines, optionally following one summary and a blank line in the module docstring."""
    lines = doc.split("\n")
    frames = _frames(lines)
    if not frames:
        return []
    node = expr.value
    raw = ast.get_source_segment(text, node) or ""
    origin = offsets[node.lineno - 1] + node.col_offset
    opening = re.match(r"""[rRuU]?('''|\"\"\")""", raw)
    if not opening or raw != opening[0] + doc + opening[1]:
        return [Header("", (), (Diagnostic(origin, "expected one literal header without escapes or concatenation"),))]
    positions = offsets[node.lineno - 1 : node.end_lineno]
    positions[0] = origin + len(opening[0])
    result: list[Header] = []
    for index in frames:
        if not result and index and lines[:index] != [""] and not (index == 2 and lines[0].strip() and not lines[1]):
            return [Header("", (), (Diagnostic(origin, "expected one summary and a blank line before the header"),))]
        end = len(lines) - int(not lines[-1])
        result.append(_check(lines[index:end], positions[index:end], filename))
    return result


def inspect_header(source: bytes, filename: str) -> Header:
    """Inspect one Python source and basename without evaluating expressions or importing its dependencies.

    Return an empty location for missing or ambiguous headers and invalid source. A comment
    header can retain its location even when the independent module docstring is missing.
    Validate semantic claims and the quality of docstrings separately.
    """
    if b"\x00" in source:
        return Header("", (), (Diagnostic(source.index(b"\x00"), "NUL byte in Python source"),))
    try:
        text, codec, offsets = _positions(source)
    except UnicodeDecodeError as error:
        return Header("", (), (Diagnostic(error.start, "invalid Python source bytes"),))
    except (SyntaxError, LookupError, ValueError) as error:
        return Header("", (), (Diagnostic(0, str(error)),))
    lines = text.split("\n")
    try:
        # Check completeness and compiler rules such as future import placement. Discard the code object.
        if codeop.compile_command(text, filename, "exec") is None:
            return Header("", (), (Diagnostic(len(source), "incomplete Python syntax at end of file"),))
        tree = ast.parse(text, filename)
    except SyntaxError as error:
        row = min(max(error.lineno or 1, 1), len(lines)) - 1
        prefix = lines[row][: max((error.offset or 1) - 1, 0)]
        position = offsets[row] + len(prefix.encode(codec))
        return Header("", (), (Diagnostic(position, f"invalid Python syntax: {error.msg}"),))
    candidates = _comments(lines, offsets, 0, filename)
    doc = ast.get_docstring(tree, clean=False)
    if doc is not None:
        first = tree.body[0]
        assert isinstance(first, ast.Expr) and first.end_lineno
        candidates.extend(_docstring(text, first, doc, offsets, filename))
        if len(tree.body) == 1 or tree.body[1].lineno > first.end_lineno:
            candidates.extend(_comments(lines, offsets, first.end_lineno, filename))
    header = _unique(candidates, "Python")
    if header.text and (not doc or not doc.strip()):
        return header._replace(issues=(*header.issues, Diagnostic(0, "missing module docstring")))
    return header


def inspect_blocks(blocks: list[tuple[list[str], list[int]]], filename: str) -> Header:
    """Check native comment bodies paired with physical byte offsets, ignoring unframed license blocks.

    Require each header to occupy its own block. Never join unrelated comments or
    accept a later candidate to replace a broken first frame.
    """
    candidates: list[Header] = []
    for lines, offsets in blocks:
        if len(lines) != len(offsets):
            raise ValueError("expected one byte offset per comment line")
        frames = _frames(lines)
        if not frames:
            continue
        if candidates or len(frames) > 1:
            return Header("", (), (Diagnostic(offsets[frames[-1]], "duplicate comment file header"),))
        candidates.append(_check(lines, offsets, filename))
    return _unique(candidates, "comment")
