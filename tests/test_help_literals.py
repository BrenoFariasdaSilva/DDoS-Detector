"""Check that generated help stays literal without Make expansion or shell use."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from Scripts.help_literals import encode_pages, page_reference, verify_pages


def test_canonical_pages() -> None:
    """Require stable order, exact encoding and byte-level freshness."""
    pages = [("z", "last"), ("first.name-1", "Résumé  #1")]
    encoded = encode_pages(pages)
    assert (
        encoded
        == (
            "\n# Contract: Store literal help for first.name-1. Read only through the Make value function.\n"
            "override define HELP_PAGE_first.name-1\nRésumé  #1\nendef\n"
            "\n# Contract: Store literal help for z. Read only through the Make value function.\n"
            "override define HELP_PAGE_z\nlast\nendef\n"
        ).encode()
    )
    verify_pages(encoded, reversed(pages))
    for changed in (encoded[:-1], encoded.replace(b"\n", b"\r\n"), encoded + b" "):
        with pytest.raises(ValueError, match="stale"):
            verify_pages(changed, pages)


def test_unique_pages() -> None:
    """Require a nonempty set of unique target definitions."""
    with pytest.raises(ValueError, match="no help"):
        encode_pages([])
    with pytest.raises(ValueError, match="duplicate"):
        encode_pages([("a", "one"), ("a", "two")])


@pytest.mark.parametrize("target", ["", "a b", "a\nb", "a)", "-f", "$(error expanded)", "a:b", "a#b"])
def test_invalid_target(target: str) -> None:
    """Reject target injection in both declarations and output directives."""
    with pytest.raises(ValueError, match="target"):
        page_reference(target)
    with pytest.raises(ValueError, match="target"):
        encode_pages([(target, "usage")])


@pytest.mark.parametrize(
    "page",
    [
        "",
        "  ",
        "page\n",
        "page\rline",
        "page\x00",
        "page\ttext",
        "page\\",
        "page\\  \nnext",
        "x\n endef # finish\ninclude extra",
        "x\nendef\n$(error expanded)",
        "define EXTRA\nx",
        " override define EXTRA",
        "endef=trick",
    ],
)
def test_invalid_page(page: str) -> None:
    """Fail closed on ambiguous text and definition or continuation injection."""
    with pytest.raises(ValueError):
        encode_pages([("good", "text"), ("bad", page)])


@pytest.mark.parametrize("executable", ["make", "gmake"])
def test_literal_output(executable: str, tmp_path: Path) -> None:
    """Verify exact parallel output with a shell tripwire and no other tools."""
    make = shutil.which(executable)
    if os.name != "posix" or not make:
        pytest.skip(f"POSIX and {executable} required")
    root = tmp_path / "help fixture"
    root.mkdir()
    shell = root / "sentinel"
    shell.write_bytes(b"#!/bin/sh\necho invoked >> marker\nexit 97\n")
    shell.chmod(0o700)
    page = (
        "  Résumé  #1: ($9), % 'quotes' | = [a] {b} : ; ! \\path\n"
        "# literal comment\n\n"
        "include missing.mk\n"
        "$(file >marker,attempt) $(shell echo attempt) $(error expanded) $@ $$ ${HOME}\n"
        "  end of page"
    )
    source = encode_pages([("sample-name", page)])
    source += (page_reference("sample-name") + "\n.PHONY: help\nhelp: ;\n").encode()
    (root / "Makefile").write_bytes(source)
    for parallelism in ("-j1", "-j4"):
        result = subprocess.run(
            [make, "-s", parallelism, "SHELL=./sentinel", "HELP_PAGE_sample-name=wrong", "help"],
            env={"HOME": str(root), "PATH": str(root)},
            cwd=root,
            capture_output=True,
            timeout=10,
        )
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert result.stdout == (page + "\n").encode()
        assert sorted(path.name for path in root.iterdir()) == ["Makefile", "sentinel"]
        assert (root / "Makefile").read_bytes() == source
