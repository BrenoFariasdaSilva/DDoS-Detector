"""Check native header locations without loading shell, build or configuration inputs.

================================================================================
Hash Comment Header Tests (test_hash_headers.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Verifies that only leading comments in supported formats provide header evidence.

Core capabilities:
    - Checks preambles, original byte locations and both reviewed TSV paths.
    - Rejects misplaced headers, unsupported formats and conflicting evidence.

Usage:
    - Run python -m pytest tests/test_hash_headers.py in the repository.

Outputs:
    - Reports assertions through pytest. A sentinel would reveal unsafe execution.

Notes & conventions:
    - The launcher examples are inert strings. Tests never source them.

Execution Modes:
    - Runs under pytest with parameterized host and error cases.

TODOs:
    - No additional test scenarios are currently planned.

Dependencies:
    - Requires pytest, the header readers and the two embedded input inventories.
"""

from pathlib import Path

import pytest

from Scripts.hash_headers import inspect_header, supports
from Scripts.python_headers import inspect_header as python_header

_ROOT = Path(__file__).resolve().parents[1]


def _block(path: str) -> bytes:
    """Render a hash-comment fixture from this test module's validated ten-field header."""
    assert __doc__
    text = __doc__.split("\n\n", 1)[1].replace("test_hash_headers.py", Path(path).name)
    return "".join(f"# {line}\n" if line else "#\n" for line in text.splitlines()).encode()


@pytest.mark.parametrize("path", ["Scripts/hash_headers.py", "tests/test_hash_headers.py", "Scripts/python_headers.py"])
def test_own_headers(path: str) -> None:
    """Retain valid module headers in the reader, shared adapter and their tests."""
    assert not python_header((_ROOT / path).read_bytes(), Path(path).name).issues


@pytest.mark.parametrize("path", ["Scripts/embedded_decisions.tsv", "Scripts/embedded_sources.tsv"])
def test_embedded_catalogues(path: str) -> None:
    """Use actual inventories, supplying a separated header in memory while a legacy table lacks one."""
    data = (_ROOT / path).read_bytes()
    if path.endswith("embedded_sources.tsv") and data.startswith(b"# Host\t"):
        data = _block(path) + b"\n" + data
    result = inspect_header(data, path)
    assert not result.issues and "# Host" not in result.text
    assert not supports("other/" + path)


@pytest.mark.parametrize(
    "path",
    (
        "Makefile .github/workflows/build.yml config.yaml.example .streamlit/config.toml CITATION.cff "
        ".env.example .flake8 .gitattributes .gitignore requirements-dev.txt requirements-demo.in"
    ).split(),
)
def test_reviewed_formats(path: str) -> None:
    """Use the literal basename of each reviewed configuration and build input."""
    assert not inspect_header(_block(path), path).issues
    assert inspect_header(_block("wrong"), path).issues


@pytest.mark.parametrize(
    "path",
    [
        "../Makefile",
        "/src/test.sh",
        "Scripts//embedded_sources.tsv",
        "private.tsv",
        "containers/demo.Dockerfile.dockerignore",
        "requirements-demo.lock",
        "requirements.txt",
        "Scripts/generated.sha256",
        "data.csv",
        "package.json",
        "worker.py",
    ],
)
def test_unsafe_format(path: str) -> None:
    """Reject unknown and protected paths even if the content resembles a structurally valid header."""
    assert not supports(path)
    assert "unsupported" in inspect_header(_block(path), path).issues[0].message


@pytest.mark.parametrize(
    ("path", "prefix"),
    [
        ("Makefile", "build:\n\t"),
        ("Makefile", "define SAMPLE\n"),
        ("ci.yml", "run: |\n  "),
        ("a.sh", "cat <<EOF\n"),
        ("a.sh", "echo '# comment'\n"),
        ("x.toml", 'value = """\n'),
        ("ci.yml", "# stray\nvalue: >\n"),
        ("a.sh", "##"),
        ("Dockerfile", "FROM scratch\n"),
    ],
)
def test_nonleading_markers(path: str, prefix: str) -> None:
    """Exclude recipe text, quoted values, document bodies and stray hash characters."""
    assert inspect_header(prefix.encode() + _block(path), path).issues


def test_shell_preamble(tmp_path: Path) -> None:
    """Keep a shebang and shellcheck directive ahead of the header without sourcing subsequent commands."""
    marker = tmp_path / "unexpected"
    data = b"#!/bin/sh\n# shellcheck shell=sh\n" + _block("run.sh") + f"touch '{marker}'\n".encode()
    assert not inspect_header(data, "run.sh").issues
    assert not marker.exists()
    assert inspect_header(b"\n" + data, "run.sh").issues


def test_docker_directives() -> None:
    """Require Docker directives to precede ordinary comments without duplication."""
    path = "containers/demo.Dockerfile"
    directive = b"# syntax=docker/dockerfile:1\n"
    block = _block(path)
    assert not inspect_header(directive + b"# escape=\x60\n" + block + b"FROM scratch\n", path).issues
    for data in (block + b"\n" + directive, directive * 2 + block, b"# preamble\n" + directive + block):
        assert inspect_header(data, path).issues


def test_original_offsets() -> None:
    """Retain original BOM, UTF-8 and CRLF byte positions through shared field diagnostics."""
    data = ("\ufeff# café\n".encode() + _block("ci.yml")).replace(b"\n", b"\r\n")
    assert inspect_header(data, "ci.yml").offsets[0] == data.index(b"=" * 80)
    issue = inspect_header(data.replace(b"2027", b"0000"), "ci.yml").issues[0]
    assert issue.offset == data.index(b"Created")
    for suffix in (b"\0", b"\xff", b"\r"):
        assert inspect_header(data + suffix, "ci.yml").issues[0].offset == len(data)
    assert "duplicate" in inspect_header(data + _block("ci.yml"), "ci.yml").issues[0].message


@pytest.mark.parametrize("word", ["\u00a0", "\v", "\f"])
def test_shell_word_before_header(word: str) -> None:
    """Reject nonblank shell words even when Unicode classifies the entire line as whitespace."""
    source = f"#!/bin/sh\n{word}\n".encode() + _block("run.sh")
    assert "missing" in inspect_header(source, "run.sh").issues[0].message


def test_preamble_blanks() -> None:
    """Skip horizontal shell blanks while retaining form feed as legal Python whitespace."""
    assert not inspect_header(b"#!/bin/sh\n \t \n" + _block("run.sh"), "run.sh").issues
    source = b"\f\n" + _block("run.py") + b'"""Document a test module."""\n'
    assert not python_header(source, "run.py").issues
