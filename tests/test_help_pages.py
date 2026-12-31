"""Check operation page contracts with public fixture data only."""

from dataclasses import replace

import pytest

from Scripts.help_pages import NoArguments, Operation, _platforms, render_page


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


def test_optionless_page() -> None:
    """Preserve false and zero while separating optional logs from mandatory sections."""
    page = render_page("inspect", _operation())
    assert page.startswith("Target: inspect\nPurpose: List fixture entries.\nInvocation: make inspect\n")
    assert "default 0" in page and "defaults to false" in page
    assert "No script arguments are accepted." in page
    assert "Logs:" not in page
    assert page.endswith("Example: make inspect\nExample: make inspect LIMIT=2")
    assert "Logs: Console" in render_page("inspect", replace(_operation(), logs="Console"))


@pytest.mark.parametrize("target", ["other", "inspect other", "-n", "inspect\n", "$(shell false)", ""])
def test_target_match(target: str) -> None:
    """Reject unsafe target names even when they match the record."""
    with pytest.raises(ValueError, match="operation target"):
        render_page(target, _operation())
    if target != "other":
        with pytest.raises(ValueError, match="operation target"):
            render_page(target, replace(_operation(), target=target))


@pytest.mark.parametrize("examples", [(), ("make inspector",), ("make inspect\nmake other",), ("",)])
def test_examples(examples: tuple[str, ...]) -> None:
    """Reject absent examples and invocations of other targets."""
    with pytest.raises(ValueError, match="[Ee]xample"):
        render_page("inspect", replace(_operation(), examples=examples))
