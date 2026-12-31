"""Verify offline parser records without invoking any workflow or converter."""

import argparse

import pytest

from Scripts.parser_metadata import option


def _positive(text: str) -> int:
    """Accept positive fixture counts and reject zero or negative values."""
    count = int(text)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive count")
    return count


def test_option_preserves_native_validation() -> None:
    """Capture aliases and computed defaults without changing help or parse behavior."""
    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument("-n", "--count", type=_positive, choices=range(1, 4), default=1 + 1, help="Count")
    before = cli.format_help()
    field = option(action)
    assert field.flags == ("-n", "--count")
    assert field.converter == f"{__name__}._positive"
    assert field.choices == [1, 2, 3]
    assert field.default == 2
    assert cli.format_help() == before
    assert cli.parse_args(["-n", "3"]).count == 3
    with pytest.raises(SystemExit):
        cli.parse_args(["--count", "0"])


@pytest.mark.parametrize("default", [object(), float("inf"), float("nan"), {"private": True}])
def test_unknown_defaults_fail_closed(default: object) -> None:
    """Reject values that would require an unstable or implicit text conversion."""
    cli = argparse.ArgumentParser(prog="fixture")
    with pytest.raises(ValueError, match="finite scalar"):
        option(cli.add_argument("path", default=default))
