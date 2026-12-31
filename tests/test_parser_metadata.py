"""Verify offline parser records without invoking any workflow or converter."""

import argparse
import json

import pytest

from Scripts.parser_metadata import option, snapshot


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


def _fixture(count: int = 3) -> argparse.ArgumentParser:
    """Build two command levels with dynamic groups and a computed default."""
    cli = argparse.ArgumentParser(prog="fixture", allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", aliases=["go"], help="Run a fixture")
    child = run.add_subparsers().add_parser("batch", aliases=["many"])
    child.add_argument("files", nargs="+", help="Input files")
    for name in ("cpu", "gpu"):
        group = child.add_argument_group(name)
        group.add_argument(f"--{name}", type=_positive, default=count * 2)
    switches = child.add_mutually_exclusive_group(required=True)
    switches.add_argument("--fast", action="store_true")
    switches.add_argument("--safe", action="store_true")
    return cli


def test_nested_aliases_and_group_indices() -> None:
    """Represent each child once and resolve dynamic and exclusive groups by action order."""
    cli = _fixture()
    before = cli.format_help()
    record = json.loads(snapshot(cli))["parser"]
    assert record["allow_abbrev"] is False
    selector = record["actions"][-1]
    assert selector["required"]
    (run,) = selector["commands"]
    assert run["names"] == ["run", "go"]
    assert run["summary"] == "Run a fixture"
    (batch,) = run["parser"]["actions"][-1]["commands"]
    assert batch["names"] == ["batch", "many"]
    parser = batch["parser"]
    assert parser["actions"][1]["flags"] == []
    assert parser["actions"][1]["nargs"] == "+"
    for group in parser["groups"][-2:]:
        (index,) = group["members"]
        assert parser["actions"][index]["flags"] == ["--" + group["title"]]
        assert parser["actions"][index]["default"] == 6
    assert parser["conflicts"] == [{"required": True, "members": [4, 5]}]
    assert cli.format_help() == before
