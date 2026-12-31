"""Check operation page contracts with public fixture data only."""

from dataclasses import replace

import pytest

from Scripts.help_pages import NoArguments, Operation, _platforms


def _operation() -> Operation:
    """Describe a synthetic file inspection operation with no script options."""
    return Operation(
        target="inspect",
        purpose="List fixture entries.",
        unix="Run the local listing utility.",
        windows=None,
        prerequisites="Readable sample directory.",
        presets="No injected options.",
        make="LIMIT is an integer, default 0 for all entries.",
        environment="No environment overrides.",
        yaml="demo.yaml key demo.hidden defaults to false.",
        precedence="Only YAML controls hidden files.",
        inputs="Local sample directory.",
        outputs="Names on standard output.",
        effects="Reads directory entries.",
        errors="Missing input fails.",
        quoting="Quote paths containing spaces.",
        examples=("make inspect", "make inspect LIMIT=2"),
        arguments=NoArguments.VERIFIED,
    )


def test_platforms() -> None:
    """Require one supported platform and explicitly identify unavailable operations."""
    operation = _operation()
    assert _platforms(operation) == ["Unix: Run the local listing utility.", "Windows: Unsupported"]
    assert _platforms(replace(operation, unix=None, windows="List")) == ["Unix: Unsupported", "Windows: List"]
    with pytest.raises(ValueError, match="supported platform"):
        _platforms(replace(operation, unix=None))
    with pytest.raises(ValueError, match="Windows"):
        _platforms(replace(operation, windows=" "))
