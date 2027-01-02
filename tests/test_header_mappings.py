"""Exercise protected file mappings with synthetic inventory bytes and isolated Markdown partitions.

================================================================================
External File Header Mapping Tests (test_header_mappings.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Verifies record identity, drift detection and strict manifest parsing.

Core capabilities:
    - Exercises equal content at distinct paths and conflicting records across partitions.
    - Keeps the descriptor source exception limited to the reviewed seven modules.

Usage:
    - Run python -m pytest tests/test_header_mappings.py in the repository.

Outputs:
    - Reports assertions through pytest without writing checkout data.

Notes & conventions:
    - Configuration, generated outputs and checkpoint inputs use synthetic bytes only.

Execution Modes:
    - Uses pytest discovery with isolated mapping and rejection scenarios.

TODOs:
    - No further fixture cases are currently scheduled.

Dependencies:
    - Requires pytest, repository readers and the tracked root manifest format.
"""

from hashlib import sha256
from pathlib import Path

import pytest

from Scripts.header_mappings import MANIFEST, read_mappings, reason_for
from Scripts.python_headers import inspect_header
from Scripts.web_headers import inspect_header as web_header

_ROOT = Path(__file__).resolve().parents[1]
_PART = "docs/headers/demo-assets.md"
assert __doc__
_TEXT = __doc__.split("\n\n", 1)[1].strip()


def _partition(*rows: tuple[str, str, bytes], name: str = MANIFEST) -> bytes:
    """Construct a UTF-8 partition whose records bind exact synthetic bytes to individual filenames."""
    header = _TEXT.replace("test_header_mappings.py", Path(name).name)
    body = f"<!--\n{header}\n-->\n\n# File header mappings\n"
    for path, reason, data in rows:
        text = _TEXT.replace("test_header_mappings.py", Path(path).name)
        digest = sha256(data).hexdigest()
        body += f"\n~~~text\nPath: {path}\nReason: {reason}\nSHA-256: {digest}\n{text}\n~~~\n"
    return body.encode()


def test_manifest_contracts() -> None:
    """Verify all three inline headers and parse the tracked root preamble independently of future records."""
    for path in ("Scripts/header_mappings.py", "tests/test_header_mappings.py"):
        assert not inspect_header((_ROOT / path).read_bytes(), Path(path).name).issues
    data = (_ROOT / MANIFEST).read_bytes().replace(b"\r\n", b"\n")
    assert not web_header(data, MANIFEST).issues
    assert read_mappings({MANIFEST: data.partition(b"\n~~~text\n")[0]}) == {}


def test_partitioned_records() -> None:
    """Keep filename-specific records for identical config outputs alongside binary and strict formats."""
    data = b"fixture: true\r\n"
    paired = [("config.yaml", "paired-output", data), ("config.yaml.example", "paired-output", data)]
    others = [
        ("docs/Plan d’été.png", "media", b"\xff\0"),
        ("requirements.txt", "generated", b"fixture==1\n"),
        ("requirements-demo.lock", "generated", b"locked"),
        ("containers/demo.Dockerfile.dockerignore", "strict-format", b"**\n!Makefile\n"),
    ]
    files = {path: payload for path, _, payload in paired + others}
    files[MANIFEST] = _partition(*paired)
    files[_PART] = _partition(*others, name=_PART).replace(b"\n", b"\r\n")
    result = read_mappings(files)
    assert list(result) == list(read_mappings(dict(reversed(files.items()))))
    assert set(result) == set(files) - {MANIFEST, _PART}
    for path, record in result.items():
        assert record.text.splitlines()[1].endswith(f"({Path(path).name})")
        assert files[record.partition].splitlines()[record.line - 1] == b"=" * 80
