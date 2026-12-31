"""Exercise generated Make dispatch without loading deployment or experiment settings."""

from dataclasses import replace

import pytest

from Scripts.help_dispatch import dispatch, generated_region, verify_dispatch
from Scripts.help_documentation import documentation_check
from Scripts.help_pages import NoArguments


def test_registry() -> None:
    """Render distinct platform and parameter decisions in stable target order."""
    check = documentation_check()
    fixture = replace(
        check,
        target="fixture",
        windows=None,
        examples=("make fixture",),
        arguments=NoArguments.VERIFIED,
    )
    records = [("fixture", fixture), ("check-docstrings", check)]
    output = dispatch(records)
    assert output == dispatch(reversed(records))
    assert b"Windows: Unsupported" in output and b"No script arguments are accepted." in output
    with pytest.raises(ValueError, match="target"):
        dispatch([("other", check)])
    with pytest.raises(ValueError, match="duplicate"):
        dispatch(records * 2)
    with pytest.raises(ValueError, match="reserved"):
        dispatch([("fixture", replace(fixture, purpose="# End generated operation help"))])


def test_dispatch_drift() -> None:
    """Catch changes to either a literal declaration or its routing condition."""
    region = b"\n" + generated_region()
    verify_dispatch(region)
    for damaged in (region * 2, region.replace(b"HELP_PAGE", b"OTHER"), region.replace(b"YAML:", b"Profile:")):
        with pytest.raises(ValueError, match="stale"):
            verify_dispatch(damaged)
