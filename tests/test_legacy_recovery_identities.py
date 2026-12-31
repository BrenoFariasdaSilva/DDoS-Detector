"""Pin recovery identities before editing source contracts or serialized names."""

import hashlib
import inspect
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from utils import boot_backend, ga_execution, oom_artifact


def test_source_contracts_distinguish_raw_and_semantic_identity(tmp_path: Path) -> None:
    """Only the GA semantic identity tolerates unreviewed docstring edits."""
    original = (
        b'"""Prior module."""\n'
        b'class Model:\n    """Prior model."""\n    weight = 2\n'
        b'def run_population_sweep():\n    """Prior function."""\n    return Model.weight\n'
        b'async def evaluate():\n    """Prior coroutine."""\n    return 1\n'
    )
    documented = original.replace(b"Prior", b"Updated")
    changed = documented.replace(b"weight = 2", b"weight = 3")
    semantic = []
    raw = set()
    for source in (original, documented, changed):
        semantic.append(ga_execution.semantic_sources([source] * 3))
        script = tmp_path / "genetic_algorithm.py"
        script.write_bytes(source)
        digest = oom_artifact.scientific_source_sha256(script)
        assert digest == hashlib.sha256(source).hexdigest()
        raw.add(digest)
    assert len(raw) == 3
    assert semantic[0][0] == "ga-ast-v1"
    assert semantic[0] == semantic[1]
    assert all(before != after for before, after in zip(semantic[1][1:], semantic[2][1:], strict=True))


def test_legacy_archive_requires_original_bytes_even_for_inert_edits() -> None:
    """A semantic match cannot authorize a rewritten raw-v3 archive."""
    originals = ga_execution.legacy_raw_v3_sources()
    assert ga_execution.semantic_sources(originals) == ga_execution.RAW_V3_SEMANTIC_DIGESTS
    files = dict(zip(ga_execution.GA_SOURCE_NAMES, originals, strict=True))
    for name, source in files.items():
        for addition in ("\n# documentation\n", "\nweight = 3\n"):
            stream = io.StringIO(json.dumps({**files, name: source + addition}))
            with patch.object(ga_execution.gzip, "open", return_value=stream):
                with pytest.raises(RuntimeError, match="Invalid bundled GA legacy"):
                    ga_execution.legacy_raw_v3_sources()


def test_bootstrap_preserves_exact_source_and_checks_previous_copy(tmp_path: Path) -> None:
    """Allow recorded prior bytes and refuse unrecorded changes without installing anything."""
    runner = Mock(side_effect=AssertionError("unexpected service command"))
    backend = boot_backend.Backend(
        tmp_path / "repo",
        tmp_path / "state",
        "fixture",
        "host",
        home=tmp_path,
        config_home=tmp_path / "config",
        platform="linux",
        runner=runner,
    )
    source = inspect.getsource(boot_backend._bootstrap_main)
    original = backend.bootstrap_text()
    assert original.startswith("from __future__ import annotations\n\n" + source)
    assert original == backend.bootstrap_text()
    path = backend.bootstrap_path
    assert path.is_relative_to(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(original.encode())
    path.chmod(0o600)
    record = {"bootstrap_sha256": hashlib.sha256(original.encode()).hexdigest()}
    for edited in (source.replace('"""', '"""Updated ', 1), source + "    return 99\n"):
        assert source != edited
        with patch.object(boot_backend, "inspect") as reader:
            reader.getsource.return_value = edited
            assert backend.bootstrap_text() == original.replace(source, edited, 1)
            reader.getsource.assert_called_once_with(boot_backend._bootstrap_main)
            assert backend._owned_bootstrap(record)
            with pytest.raises(boot_backend.BackendError, match="dispatcher changed"):
                backend._owned_bootstrap({})
    runner.assert_not_called()
