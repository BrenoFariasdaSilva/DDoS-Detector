"""Validate the structure of an extracted repository file header.

================================================================================
Repository File Header Validator (file_header.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Checks one header against the layout shared by stacking.py and AGENTS.md.

Core capabilities:
    - Checks the title, field alignment, calendar date, order and body layout.
    - Reports missing fields, duplicates and content gaps without opening files.

Usage:
    - Pass extracted text and the exact basename to validate_header.

Outputs:
    - Returns a tuple of diagnostics without changing the input or writing files.

Notes & conventions:
    - Provenance and factual accuracy require separate review.

Execution Modes:
    - Imported library only. All calls apply the same structural checks.

TODOs:
    - No outstanding work is recorded for this structural validator.

Dependencies:
    - Requires Python with its standard library and caller-supplied text.
"""

from datetime import date
import re

_INLINE = ("Author", "Created")
_BULLETS = ("Core capabilities", "Usage", "Outputs", "Notes & conventions", "Execution Modes", "TODOs", "Dependencies")
_FIELDS = (*_INLINE, "Description", *_BULLETS)


def _content(text: str) -> bool:
    """Require visible words or numbers and reject bare placeholders without scoring the prose."""
    words = "".join(char for char in text.casefold() if char.isalnum())
    if not text.isprintable() or text != text.strip() or (words == "na" and "/" in text):
        return False
    return bool(words) and words not in {"none", "notapplicable", "todo", "tbd", "placeholder"}


def _value(field: str, value: str) -> str:
    """Explain invalid inline attribution, including non-calendar ISO forms accepted by Python."""
    if field == "Author":
        if not _content(value):
            return "provide one nonempty Author name"
    elif field == "Created":
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            try:
                date.fromisoformat(value)
                return ""
            except ValueError:
                pass
        return "use a valid calendar date for Created in YYYY-MM-DD form"
    elif value:
        return f"move {field} content below its label"
    return ""


def _body(field: str, lines: list[str], start: int) -> list[str]:
    """Check one section body, reporting lines relative to the opening rule using a one-based start."""
    if field in _INLINE:
        return [f"line {start}: unexpected extra line after {field}"] if lines else []
    if not lines:
        return [f"line {start}: empty {field} body"]
    errors = []
    for number, line in enumerate(lines, start):
        if field == "Description":
            prefix = "    "
        elif number > start and line.startswith("        "):
            prefix = "        "
        else:
            prefix = "    - "
        text = line.removeprefix(prefix)
        if prefix == "        " and text.startswith(("- ", "* ", "+ ", "• ")):
            errors.append(f"line {number}: start {field} bullets with '    - ' instead of continuation indentation")
        elif not line.startswith(prefix) or not _content(text):
            errors.append(f"line {number}: expected {prefix!r} followed by substantive {field} text")
    return errors


def validate_header(text: str, filename: str) -> tuple[str, ...]:
    """Return structural diagnostics for a header and exact basename, or an empty tuple on success.

    Supply the two rules, title and fields without comment delimiters. LF, CRLF and CR are
    equivalent. Ignore surrounding newlines and count from the first rule as line one.
    No source is imported. Confirm original attribution and individual claims separately.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n").split("\n")
    if len(lines) < 3:
        return ("expected a title framed by two rules of 80 equals signs",)
    errors = []
    for index in (0, 2):
        if lines[index] != "=" * 80:
            errors.append(f"line {index + 1}: expected exactly 80 equals signs")
    suffix = f" ({filename})"
    title = lines[1].removesuffix(suffix)
    if not filename or "/" in filename or not lines[1].endswith(suffix):
        errors.append(f"line 2: expected the exact filename suffix {suffix!r}")
    if not _content(title):
        errors.append("line 2: supply a descriptive title before the filename")

    seen = set()
    order = -1
    headings = [
        i
        for i in range(3, len(lines))
        if lines[i] and (not lines[i][0].isspace() or ":" in lines[i] and lines[i].partition(":")[0].strip() in _FIELDS)
    ]
    if not headings or headings[0] != 3:
        errors.append("line 4: expected Author directly after the second rule")
    for index, end in zip(headings, headings[1:] + [len(lines)]):
        field = lines[index].partition(":")[0].strip()
        where = f"line {index + 1}: "
        if field not in _FIELDS:
            errors.append(where + "unknown field or unindented body text")
            continue
        position = _FIELDS.index(field)
        if field in seen:
            errors.append(where + f"duplicate {field}")
        elif position < order:
            errors.append(where + f"{field} out of order, place it before {_FIELDS[order]}")
        seen.add(field)
        order = max(order, position)
        label = field.ljust(12) + ":" if field not in _BULLETS else field + ":"
        if field in _INLINE:
            label += " "
        if not lines[index].startswith(label):
            errors.append(where + f"expected exact label {label!r}")
        elif problem := _value(field, lines[index][len(label) :]):
            errors.append(where + problem)
        body = lines[index + 1 : end]
        if field not in _INLINE and end < len(lines):
            if body and body[-1] == "":
                body.pop()
            else:
                errors.append(f"line {end + 1}: insert a blank line after {field}")
        errors.extend(_body(field, body, index + 2))
    errors.extend(f"missing {field} field" for field in _FIELDS if field not in seen)
    return tuple(errors)
