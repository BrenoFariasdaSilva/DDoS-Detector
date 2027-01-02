"""Exercise Python header discovery with isolated source bytes and live repository examples.

================================================================================
Python File Header Reader Tests (test_python_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Checks static discovery, structural validation and original byte locations.

Core capabilities:
    - Compares docstrings and full-line comments across preambles and encodings.
    - Detects execution attempts, duplicate sources and false header matches.

Usage:
    - Run python -m pytest tests/test_python_headers.py in the checkout.

Outputs:
    - Reports assertions through pytest. A sentinel file would indicate unsafe execution.

Notes & conventions:
    - The source fixtures are text for inspection and must never be executed.

Execution Modes:
    - Runs as a pytest module with parameterized byte and syntax cases.

TODOs:
    - No further reader cases are currently scheduled.

Dependencies:
    - Requires pytest, Scripts.python_headers and checkout examples.
"""

from pathlib import Path

import pytest

from Scripts.python_headers import inspect_header

_ROOT = Path(__file__).resolve().parents[1]
_NAME = "demo (v2).py"
assert __doc__
_TEXT = __doc__.split("\n\n", 1)[1].strip().replace("test_python_headers.py", _NAME)
_DOC = f'"""\n{_TEXT}\n"""\n'
_COMMENT = "".join(f"# {line}\n" if line else "#\n" for line in _TEXT.splitlines())
_SUMMARY = '"""Explain the exercise without changing runtime help."""\n'


@pytest.mark.parametrize("path", ["stacking.py", "Scripts/python_headers.py", "tests/test_python_headers.py"])
def test_python_examples(path: str) -> None:
    """Preserve physical locations for bare and summary-prefixed headers in actual Python files."""
    source = (_ROOT / path).read_bytes()
    result = inspect_header(source, Path(path).name)
    assert not result.issues
    for offset, line in zip(result.offsets, result.text.split("\n"), strict=True):
        assert source.startswith(line.encode(), offset)


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1", "cp1252"])
@pytest.mark.parametrize("template", [_DOC, _COMMENT + _SUMMARY, _SUMMARY + _COMMENT])
def test_encoded_locations(newline: str, encoding: str, template: str) -> None:
    """Resolve a malformed field to its original byte after multibyte text, comment prefixes and line breaks."""
    cookie = encoding.removesuffix("-sig")
    source = f"#!/usr/bin/python\n# coding: {cookie}\n# Licence privée\n{template}from __future__ import annotations\n"
    data = source.replace("Breno Farias", "José").replace("\n", newline).encode(encoding)
    header = inspect_header(data, _NAME)
    assert not header.issues and header.text == _TEXT.replace("Breno Farias", "José")
    assert header.offsets[0] == data.index(b"=" * 80)
    assert header.offsets[4] == data.index(b"Created")
    broken = inspect_header(data.replace(b"2027-01-02", b"2027-02-29"), _NAME)
    assert broken.issues[0].offset == data.index(b"Created")


def test_static_inspection(tmp_path: Path) -> None:
    """Prove that a valid header permits neither the module body nor its unresolved imports to run."""
    sentinel = tmp_path / "executed"
    source = _DOC + f"open({str(sentinel)!r}, 'x').close()\nimport missing_demo_dependency\n"
    assert not inspect_header(source.encode(), _NAME).issues
    assert not sentinel.exists()


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        (_DOC + "if :\n", "syntax"),
        (_DOC + "return 1\n", "syntax"),
        (_DOC + "x = 1\nfrom __future__ import annotations\n", "syntax"),
        ("# coding: utf-7\n" + _DOC, "unsupported"),
        (_COMMENT + _DOC, "duplicate"),
        (_DOC + _COMMENT, "duplicate"),
        (_COMMENT + _SUMMARY + _COMMENT, "duplicate"),
        ("value = " + _DOC, "missing"),
        (_SUMMARY + _DOC, "missing"),
        (_SUMMARY + "pass\n" + _COMMENT, "missing"),
        (_SUMMARY.rstrip() + "; pass\n" + _COMMENT, "missing"),
        ("class Nested:\n    " + _DOC, "missing"),
        ("b" + _DOC, "missing"),
        ("f" + _DOC, "missing"),
        ('"prefix" ' + _DOC, "literal"),
        (_DOC.replace("2027", r"\x32027"), "literal"),
        (_DOC.replace('"""\n=', '"""Summary.\n='), "summary"),
    ],
)
def test_ambiguous_or_invalid(source: str, problem: str) -> None:
    """Reject misplaced and computed text, conflicting evidence and invalid Python without running it."""
    result = inspect_header(source.encode(), _NAME)
    assert any(problem in issue.message for issue in result.issues), result.issues


def test_comment_without_docstring() -> None:
    """Keep the valid comment evidence separate from a missing module documentation contract."""
    result = inspect_header((_COMMENT + "pass\n").encode(), _NAME)
    assert result.text == _TEXT
    assert [issue.message for issue in result.issues] == ["missing module docstring"]


def test_trailing_comment() -> None:
    """Do not count an end-of-line comment followed by individual comment lines as a full header."""
    result = inspect_header((_SUMMARY.rstrip() + "  " + _COMMENT).encode(), _NAME)
    assert "missing" in result.issues[0].message


def test_wrong_basename() -> None:
    """Match the supplied basename exactly and locate a case mismatch at the title."""
    result = inspect_header(_DOC.encode(), _NAME.upper())
    assert result.issues[0].offset == _DOC.index("Python File Header Reader Tests")
    assert "filename" in result.issues[0].message


def test_bom_decoding_error() -> None:
    """Count the UTF-8 signature in the diagnostic offset for an invalid trailing byte."""
    source = '"""ok"""\n'.encode("utf-8-sig") + b"\xff"
    assert inspect_header(source, _NAME).issues[0].offset == source.index(b"\xff")


def test_duplicate_docstring() -> None:
    """Report a repeated frame inside the same docstring at the second rule pair."""
    source = _DOC.replace(_TEXT, _TEXT + "\n\n" + _TEXT).encode()
    issue = inspect_header(source, _NAME).issues[0]
    assert "duplicate" in issue.message and issue.offset == source.rindex(_TEXT.encode())


def test_license_frame() -> None:
    """Ignore license separators without treating the preamble as an extra header."""
    preamble = "# =====\n# Copyright and license\n# =====\n"
    assert not inspect_header((preamble + _COMMENT + _SUMMARY).encode(), _NAME).issues


def test_incomplete_module() -> None:
    """Reject an unfinished block at the end of a module with an otherwise complete header."""
    source = (_DOC + "if True:\n").encode()
    issue = inspect_header(source, _NAME).issues[0]
    assert issue.offset == len(source) and "incomplete" in issue.message


@pytest.mark.parametrize("prefix", [b"", b"#!/usr/bin/python\n", b"#!/usr/bin/python\r\n", b"\xef\xbb\xbf"])
@pytest.mark.parametrize("invalid", [b"# abc\xff", b"x=0\x00"])
def test_invalid_source_byte(prefix: bytes, invalid: bytes) -> None:
    """Locate malformed preamble bytes and NULs before signature stripping or newline normalization."""
    source = prefix + invalid + b"\r\n"
    assert inspect_header(source, _NAME).issues[0].offset == len(prefix + invalid) - 1
