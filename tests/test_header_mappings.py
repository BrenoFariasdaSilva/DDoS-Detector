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


@pytest.mark.parametrize("module", "checkpoint statistics sampling groups neighbors retry inputs".split())
def test_raw_descriptor_identity(module: str) -> None:
    """Even comment-only changes invalidate a mapping for a module hashed by t-SNE recovery."""
    path = f"utils/descriptor_{module}.py"
    files = {path: b"pass\n", MANIFEST: _partition((path, "source-identity", b"pass\n"))}
    assert path in read_mappings(files)
    files[path] += b"# new comment\n"
    with pytest.raises(ValueError, match="stale"):
        read_mappings(files)


@pytest.mark.parametrize(
    "path",
    [
        "docs/../escape.png",
        "/docs/file.png",
        "docs//x.png",
        "docs/./x.png",
        "docs/a\\x.png",
        "docs/vendor/x.png",
        "docs/tHird-party/p.png",
        "docs/third_party/p.png",
    ],
)
def test_unsafe_paths(path: str) -> None:
    """Reject noncanonical or foreign media paths even when present in the supplied mapping."""
    with pytest.raises(ValueError, match="unsupported"):
        read_mappings({path: b"", MANIFEST: _partition((path, "media", b""))})


@pytest.mark.parametrize("path", ["main.py", "utils/descriptor_summary.py", "README.md", "main.bib", "Makefile"])
def test_inline_protection(path: str) -> None:
    """A valid digest cannot extend the source identity exception to unrelated paths."""
    assert reason_for(path) is None
    with pytest.raises(ValueError, match="unsupported"):
        read_mappings({path: b"", MANIFEST: _partition((path, "source-identity", b""))})


def test_duplicate_and_deleted_targets() -> None:
    """Reject missing artifacts and repeated records both within and across manifest files."""
    row = ("LICENSE", "legal", b"notice")
    with pytest.raises(ValueError, match="missing target"):
        read_mappings({MANIFEST: _partition(row)})
    for other in ({MANIFEST: _partition(row, row)}, {_PART: _partition(row, name=_PART)}):
        with pytest.raises(ValueError, match="duplicate"):
            read_mappings({row[0]: row[2], MANIFEST: _partition(row), **other})


@pytest.mark.parametrize(
    ("old", "new"),
    [(b"legal", b"invented"), (b"(NOTICE)", b"(OTHER)"), (b"SHA-256: ", b"SHA-256: 0"), (b"~~~text", b"~~~js")],
)
def test_corrupt_record(old: bytes, new: bytes) -> None:
    """Reject unapproved reasons, wrong filenames, malformed hashes and executable fence labels."""
    data = _partition(("NOTICE", "legal", b"fixture"))
    assert old in data
    with pytest.raises(ValueError):
        read_mappings({"NOTICE": b"fixture", MANIFEST: data.replace(old, new)})


def test_manifest_boundaries() -> None:
    """Require the root partition, its valid inline header and a closed set of manifest paths and content."""
    with pytest.raises(ValueError, match="missing"):
        read_mappings({})
    with pytest.raises(ValueError, match="partition path"):
        read_mappings({MANIFEST: _partition(), "docs/headers/../other.md": _partition()})
    for data in (_partition().replace(b"Usage:", b"Use:"), _partition() + b"unparsed record\n"):
        with pytest.raises(ValueError):
            read_mappings({MANIFEST: data})


@pytest.mark.parametrize("extra", [b"\r    - Extra text.", b"\r~~~"])
def test_bare_carriage_return(extra: bytes) -> None:
    """Reject hidden lines and closing fences even within the last line of an otherwise valid header."""
    data = _partition(("NOTICE", "legal", b"fixture")).replace(b"\n~~~\n", extra + b"\n~~~\n")
    with pytest.raises(ValueError, match="partition structure"):
        read_mappings({"NOTICE": b"fixture", MANIFEST: data})
