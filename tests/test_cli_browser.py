"""Check source-bound exclusions without executing browser or command code."""

from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.cli_rollout import REGISTRY, compare_sources

_PATH = "website/public/copy.js"
_SOURCE = (Path(__file__).resolve().parents[1] / _PATH).read_bytes()
_BASE = {"tool.py": b"parser.add_argument('--name')", _PATH: _SOURCE}


def _decision(source: bytes = _SOURCE) -> dict[str, str]:
    """Model a registry edit independently of the approval list."""
    return {"path": _PATH, "sha256": sha256(source).hexdigest(), "browser": "Clipboard button"}


def _files(*rows: object) -> dict[str, bytes]:
    """Build tracked snapshots containing literal review records."""
    return {**_BASE, REGISTRY: ('"""Registry."""\nREVIEWS = ' + repr(json.dumps(rows))).encode()}


def test_exclusion_evidence() -> None:
    """Expose a deterministic decision without claiming an entry or hiding pending sources."""
    files = _files(_decision())
    result = compare_sources(_BASE, files, {})
    result.require_valid(final=False)
    assert result == compare_sources(_BASE, dict(reversed(list(files.items()))), {})
    assert result.excluded == ((_PATH, sha256(_SOURCE).hexdigest(), "Clipboard button"),)
    assert not result.entries and result.pending == ("tool.py unclassified",)
    with pytest.raises(ValueError, match="unknown argument"):
        result.require_valid(final=True)


def test_invalid_decisions() -> None:
    """Reject missing reasons, duplicate rows, mixed ownership and consumer removal."""
    row = _decision()
    command = {"path": _PATH, "sha256": row["sha256"], "entries": ["one", "two"], "pending": ""}
    for files in (
        _files(row, row),
        _files(row, command),
        _files({**row, **command}),
        _files({**row, "browser": "  "}),
        _files({**row, "browser": "one\ntwo"}),
    ):
        with pytest.raises(ValueError):
            compare_sources(_BASE, files, {})
    with pytest.raises(ValueError, match="lost review"):
        compare_sources(_files(command), _files(row), {}).require_valid(final=False)


def test_changed_browser_source() -> None:
    """Reject renamed assets, stale bytes and unilateral updates of registry digests."""
    changed = _SOURCE + b"\n"
    alias = "other.sh"
    with pytest.raises(ValueError, match="unapproved"):
        compare_sources(_BASE, {**_files({**_decision(), "path": alias}), alias: _SOURCE}, {})
    for row, error in ((_decision(), "stale"), (_decision(changed), "unapproved")):
        with pytest.raises(ValueError, match=error):
            compare_sources(_BASE, {**_files(row), _PATH: changed}, {})


@pytest.mark.parametrize(
    "binding",
    [b"process['argv']", b"import {argv} from 'node:process'", b"require('./tool')", b"globalThis[key]", b"eval(text)"],
)
def test_unsafe_approval(binding: bytes) -> None:
    """Fail even after both pins change for a script containing dynamic or command input."""
    changed = _SOURCE + b"\n" + binding
    row = _decision(changed)
    with patch.dict("Scripts.cli_rollout._BROWSER", {_PATH: row["sha256"]}):
        with pytest.raises(ValueError, match="unapproved"):
            compare_sources(_BASE, {**_files(row), _PATH: changed}, {})
