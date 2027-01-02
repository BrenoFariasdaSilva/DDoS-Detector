"""Check leading web comments against inert markup, scripts and styles.

================================================================================
Web Header Reader Tests (test_web_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Verifies header placement and source locations without executing web content.

Core capabilities:
    - Covers supported preambles and native comment styles.
    - Rejects nested, misplaced and duplicate headers and protected sources.

Usage:
    - Run python -m pytest tests/test_web_headers.py from the repository root.

Outputs:
    - Reports assertion results through pytest without generating web assets.

Notes & conventions:
    - Uses AGENTS.md as a live Markdown example and isolated strings for mutations.

Execution Modes:
    - Ordinary pytest discovery with parameterized language cases.

TODOs:
    - No additional web header tests are currently scheduled.

Dependencies:
    - Uses pytest, the repository header readers and local checkout examples.
"""

from pathlib import Path

import pytest

from Scripts.python_headers import inspect_header as python_header
from Scripts.web_headers import inspect_header, supports

_ROOT = Path(__file__).resolve().parents[1]
assert __doc__
_TEXT = __doc__.split("\n\n", 1)[1].strip()


def _block(name: str) -> str:
    """Wrap a validated header in the native multiline delimiters for the requested fixture."""
    text = _TEXT.replace("test_web_headers.py", name)
    if name.endswith((".md", ".html")):
        return f"<!--\n{text}\n-->\n"
    return f"/*\n{text}\n*/\n"


@pytest.mark.parametrize("name", ["Scripts/python_headers.py", "Scripts/web_headers.py", "tests/test_web_headers.py"])
def test_reader_contracts(name: str) -> None:
    """Require structurally valid Python headers on the adapters, reader and tests."""
    assert not python_header((_ROOT / name).read_bytes(), Path(name).name).issues


def test_repository_markdown() -> None:
    """Locate the live contributor instructions immediately inside their opening HTML comment."""
    data = (_ROOT / "AGENTS.md").read_bytes()
    result = inspect_header(data, "AGENTS.md")
    assert not result.issues and result.offsets[0] == data.index(b"=" * 80)


@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        ("Read me.md", "---\ntitle: résumé\n---\n"),
        ("intro.md", "+++\ntitle = 'Résumé'\n+++\n"),
        ("index.html", "<!DOCTYPE html>\n<!-- license -->\n"),
        ("view.js", "#!/usr/bin/env node\n'use strict';\n"),
        ("app.js", '// setup\n"use client";\n'),
        ("page.css", '@charset "UTF-8";\n'),
    ],
)
def test_directives(name: str, prefix: str) -> None:
    """Retain byte positions through native preambles and CRLF, including multibyte metadata."""
    data = (prefix + _block(name)).replace("\n", "\r\n").encode()
    result = inspect_header(data, "site/" + name)
    assert not result.issues and result.offsets[0] == data.index(b"=" * 80)
    broken = inspect_header(data.replace(b"2027", b"0000"), name)
    assert broken.issues[0].offset == data.index(b"Created")


@pytest.mark.parametrize("marker", ["// ", " * "])
def test_script_comments(marker: str) -> None:
    """Strip uniform JavaScript comment markers without shifting content origins."""
    body = "".join(marker + line + "\n" for line in _TEXT.replace("test_web_headers.py", "x.js").splitlines())
    data = (body if marker.startswith("/") else "/**\n" + body + " */").encode()
    result = inspect_header(data, "x.js")
    assert not result.issues and result.offsets[3] == data.index(b"Author")


@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        ("x.md", "~~~html\n"),
        ("x.md", "    "),
        ("x.md", "---\n"),
        ("x.md", "<!--\n"),
        ("x.html", "<div>\n"),
        ("x.html", "<script>\n"),
        ("x.html", "<!-->"),
        ("x.js", "const text = '"),
        ("x.js", "/*\n"),
        ("x.js", "// safe\u2028run()\n"),
        ("x.js", "// safe\u2029run()\n"),
        ("x.css", "a { content: '\n"),
        ("x.css", "/*"),
        ("x.css", '@charset "wrong";\n'),
    ],
)
def test_embedded_or_malformed(name: str, prefix: str) -> None:
    """Do not treat text hidden in literals, nested markup or malformed wrappers as a leading header."""
    assert inspect_header((prefix + _block(name)).encode(), name).issues


@pytest.mark.parametrize("name", ["x.md", "x.html", "x.css", "x.js"])
def test_ambiguous_frames(name: str) -> None:
    """Reject missing closers, extra payload, duplicate fields and a second header starting on its opener."""
    block = _block(name)
    for text in (
        block.rsplit("\n", 2)[0],
        block.replace("\n", " unrelated text\n", 1),
        block.rsplit("\n", 2)[0] + "\nunrelated\n" + block.rsplit("\n", 2)[1],
        block + block.rsplit("\n", 2)[1],
        block.replace("Usage:", "Usage:\nUsage:"),
        block + block.replace("\n", " ", 1),
    ):
        assert inspect_header(text.encode(), name).issues


@pytest.mark.parametrize(
    "path",
    ["docs/architecture/experimental-path/index.html", "vendor/a.js", "site/node_modules/a.css", "../x.js", "/x.md"],
)
def test_unsupported_sources(path: str) -> None:
    """Reject unsafe paths even when their bytes would satisfy structural checks."""
    assert not supports(path) and inspect_header(_block(Path(path).name).encode(), path).issues


@pytest.mark.parametrize("marker", ["---", "+++"])
@pytest.mark.parametrize("fence", ["```", "~~~~"])
@pytest.mark.parametrize("indent", ["", " ", "  ", "   "])
def test_front_matter_fence(marker: str, fence: str, indent: str) -> None:
    """A Markdown fence can enclose both the apparent metadata terminator and a header example."""
    prefix = f"{marker}\n{indent}{fence}html\n{marker}\n"
    source = prefix + _block("guide.md") + fence + "\n"
    assert inspect_header(source.encode(), "guide.md").issues


@pytest.mark.parametrize("content", ['title: "```html"', 'title: "~~~"', "notes: |\n    ```html\n    ```"])
def test_metadata_scalar(content: str) -> None:
    """Quoted fence text and deeply indented literal content cannot open top-level code fences."""
    source = f"---\n{content}\n---\n" + _block("guide.md")
    assert not inspect_header(source.encode(), "guide.md").issues


@pytest.mark.parametrize("comment", ["<!--hello<!--->", "<!--hello<!-->"])
def test_overlapping_comment_delimiters(comment: str) -> None:
    """Reject an embedded opener even when its final hyphens also belong to the first closing delimiter."""
    source = comment + "\n" + _block("index.html")
    assert inspect_header(source.encode(), "index.html").issues
