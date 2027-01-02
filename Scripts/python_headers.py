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


def _positions(source: bytes) -> tuple[str, str, list[int]]:
    """Decode common Python source encodings and index physical lines before normalizing newlines."""
    # Validate before detect_encoding strips the signature and loses the original byte origin.
    if source.startswith(codecs.BOM_UTF8):
        source.decode("utf-8")
    encoding, _ = tokenize.detect_encoding(io.BytesIO(source.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).readline)
    codec = codecs.lookup(encoding).name
    if codec not in {"ascii", "utf-8", "utf-8-sig", "iso8859-1", "cp1252"}:
        raise ValueError(f"unsupported Python source encoding {encoding}")
    text = source.decode(codec)
    offsets = [len(codecs.BOM_UTF8) if source.startswith(codecs.BOM_UTF8) else 0]
    offsets.extend(match.end() for match in re.finditer(rb"\r\n?|\n", source))
    return text.replace("\r\n", "\n").replace("\r", "\n"), codec.removesuffix("-sig"), offsets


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


def _comments(lines: list[str], offsets: list[int], start: int, filename: str) -> list[Header]:
    """Read consecutive full-line comments and preambles only up to the next Python statement."""
    result: list[Header] = []
    while start < len(lines):
        if not lines[start].strip():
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
