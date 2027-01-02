"""Check file header diagnostics against repository examples and isolated text mutations.

================================================================================
Repository Header Structure Tests (test_file_header.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Exercises the shared header layout without executing inspected source.

Core capabilities:
    - Checks established headers and the two files defining this test boundary.
    - Varies one structural property at a time to verify relevant diagnostics.

Usage:
    - Run python -m pytest tests/test_file_header.py from the repository root.

Outputs:
    - Reports pytest assertions without writing header changes.

Notes & conventions:
    - Reads the example files as UTF-8. Semantic review remains independent.

Execution Modes:
    - Uses ordinary pytest discovery and parametrized cases.

TODOs:
    - No additional cases are currently scheduled.

Dependencies:
    - Requires pytest, Scripts.file_header and the referenced checkout files.
"""

from pathlib import Path

import pytest

from Scripts.file_header import validate_header

_ROOT = Path(__file__).resolve().parents[1]
_RULE = "=" * 80


def _example(path: str) -> str:
    """Read the framed portion of a known checkout example as plain text without importing its module."""
    source = (_ROOT / path).read_text(encoding="utf-8")
    marker = "-->" if path == "AGENTS.md" else '"""'
    start = source.index(_RULE)
    return source[start : source.index(marker, start)]


@pytest.mark.parametrize("path", ["stacking.py", "AGENTS.md", "Scripts/file_header.py", "tests/test_file_header.py"])
def test_repository_examples(path: str) -> None:
    """Accept the original Python and Markdown layouts and both new module headers."""
    assert validate_header(_example(path), Path(path).name) == ()


_VALID = f"""{_RULE}
Fixture Guide (guide.md)
{_RULE}
Author      : Test Author
Created     : 2024-04-09
Description :
    Guides readers through the fixture.

Core capabilities:
    - Demonstrates each field.

Usage:
    - Read this example as text.

Outputs:
    - Produces no files.

Notes & conventions:
    - Uses synthetic metadata.

Execution Modes:
    - None. This is prose.

TODOs:
    - No pending tasks.

Dependencies:
    - Requires a text reader."""


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("name", ["データ (v.2) + $.py", "a [b] #c!.md", ".gitignore"])
def test_literal_filenames(name: str, newline: str) -> None:
    """Match punctuation and Unicode literally with each supported line ending and a leap day."""
    text = _VALID.replace("guide.md", name).replace("2024-04-09", "2024-02-29")
    assert validate_header(text.replace("\n", newline), name) == ()
    assert any("filename" in issue for issue in validate_header(text, name.upper()))


@pytest.mark.parametrize("created", ["2026-02-29", "2024-13-01", "0000-01-01", "20250101", "2025-W01-1", "2025-1-1"])
def test_calendar_date(created: str) -> None:
    """Reject nonexistent dates and valid ISO variants outside the required calendar spelling."""
    issues = validate_header(_VALID.replace("2024-04-09", created), "guide.md")
    assert any("line 5" in issue and "YYYY-MM-DD" in issue for issue in issues)


@pytest.mark.parametrize(
    ("before", "after", "diagnostic"),
    [
        (_RULE, "=" * 79, "line 1"),
        ("(guide.md)\n" + _RULE, "(guide.md)\n" + "=" * 81, "line 3"),
        ("Fixture Guide", "...", "descriptive title"),
        ("Author      :", "Author     :", "exact label"),
        ("Test Author", "---", "Author"),
        ("Test Author", "", "Author"),
        ("Author      : Test Author\n", "", "missing Author"),
        ("Created", "Author      : Another\nCreated", "duplicate Author"),
        ("Description :", "Description: text", "exact label"),
        ("Description :", "Description : inline", "move Description"),
        ("    Guides", "   Guides", "Description text"),
        ("Usage:", "Usage:\n\nUsage:", "duplicate Usage"),
        ("Usage:", "Usage:\n    Usage:", "duplicate Usage"),
        ("Usage:", "usage:", "missing Usage"),
        ("Usage:", "Usage :", "exact label"),
        ("Usage:", "Unknown:\n\nUsage:", "unknown field"),
        ("\n\nUsage:", "\nUsage:", "blank line"),
        ("    - Read", "\t- Read", "Usage text"),
        ("    - Read", "        Read", "Usage text"),
        ("    - Read", "    - \n    - Read", "Usage text"),
        ("    - Read", "    - !!!\n    - Read", "Usage text"),
        ("    - None. This is prose.", "    - N/A", "Execution Modes text"),
        ("    - None. This is prose.\n", "", "empty Execution Modes"),
        ("Dependencies:", "Dependencies:\n    - TBD", "Dependencies text"),
    ],
)
def test_malformed_header(before: str, after: str, diagnostic: str) -> None:
    """Locate the broken rule, attribution, heading or body even when later fields are still valid."""
    assert not validate_header(_VALID, "guide.md") and before in _VALID
    issues = validate_header(_VALID.replace(before, after, 1), "guide.md")
    assert any(diagnostic in issue for issue in issues), issues


def test_reordered_fields() -> None:
    """Reject swapped headings even though every required field occurs exactly once."""
    text = _VALID.replace("Usage:", "@").replace("Outputs:", "Usage:").replace("@", "Outputs:")
    assert any("Usage out of order" in issue for issue in validate_header(text, "guide.md"))


def test_missing_fields() -> None:
    """List all missing labels for a well-framed title and reject an empty input."""
    assert validate_header("", "x.py")
    issues = validate_header(f"{_RULE}\nExample header (x.py)\n{_RULE}", "x.py")
    assert sum(issue.startswith("missing ") for issue in issues) == 10


@pytest.mark.parametrize("placeholder", ["(N/A)", "N / A", "N/A!"])
def test_unexplained_placeholder(placeholder: str) -> None:
    """Reject decorated N/A when it is the only content for an inapplicable field."""
    text = _VALID.replace("None. This is prose.", placeholder)
    assert any("Execution Modes text" in issue for issue in validate_header(text, "guide.md"))


@pytest.mark.parametrize("marker", ["-", "*", "+", "•"])
def test_misplaced_bullet(marker: str) -> None:
    """Keep list markers at the item indentation even when following a valid first item."""
    text = _VALID.replace("each field.", f"each field.\n        {marker} Specifies defaults.")
    assert any("Core capabilities" in issue for issue in validate_header(text, "guide.md"))


def test_short_name_and_prose() -> None:
    """Preserve a short name, an explained exception and a wrapped option spelling."""
    text = _VALID.replace("Test Author", "Na").replace("None.", "N/A!")
    text = text.replace("each field.", "each field and the\n        --help option.")
    assert validate_header(text, "guide.md") == ()
