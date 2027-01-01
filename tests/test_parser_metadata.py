"""Verify offline parser records without invoking any workflow or converter."""

import argparse
from functools import partial
import json

import pytest

from Scripts.parser_metadata import option, snapshot, verify_snapshot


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


def test_freshness_checks_entire_record() -> None:
    """Require all fields, including nested defaults and aliases, in stable canonical form."""
    expected = snapshot(_fixture())
    verify_snapshot(_fixture(), expected)
    incomplete = json.loads(expected)
    del incomplete["parser"]["actions"][0]["help"]
    for stale in (
        "",
        expected.replace('"go"', '"start"'),
        snapshot(_fixture(4)),
        json.dumps(incomplete, sort_keys=True, separators=(",", ":")) + "\n",
    ):
        with pytest.raises(ValueError, match="metadata differs"):
            verify_snapshot(_fixture(), stale)


def test_action_changes_invalidate_snapshot() -> None:
    """Detect changed choices, converters and version text independently."""
    cli = argparse.ArgumentParser(prog="fixture")
    count = cli.add_argument("--count", choices=[1, 2], type=int)
    cli.add_argument("--version", action="version", version="1")
    initial = snapshot(cli)
    count.choices = [1, 3]
    changed = snapshot(cli)
    assert initial != changed
    count.type = _positive
    assert changed != snapshot(cli)
    assert json.loads(initial)["parser"]["actions"][-1]["version"] == "1"


def test_lazy_choices_are_never_consumed() -> None:
    """Reject a one-shot choice source without advancing the native parser iterator."""
    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument("--mode")
    values = iter(["first", "second"])
    setattr(action, "choices", values)
    with pytest.raises(ValueError, match="ordered reusable"):
        snapshot(cli)
    assert next(values) == "first"


def test_pipeline_registration_is_passive() -> None:
    """Keep the real Stacking cache switch, optional count and injected validator intact."""
    from utils.stacking.cli_config import register_pipeline_options

    def reject(text: str) -> int:
        """Fail if inspection invokes the injected Stacking validation callback."""
        raise AssertionError(text)

    cli = argparse.ArgumentParser(prog="stacking")
    register_pipeline_options(cli, reject, _positive)
    actions = json.loads(snapshot(cli))["parser"]["actions"]
    assert [item["flags"] for item in actions] == [action.option_strings for action in cli._actions]
    (rerun,) = [item for item in actions if item["dest"] == "rerun_cached_experiments"]
    assert (rerun["nargs"], rerun["const"], rerun["default"]) == ("?", 1, None)
    assert rerun["converter"] == f"{__name__}.{reject.__qualname__}"


def test_documentation_and_ablation_factories() -> None:
    """Match native help order, boolean aliases and suppression in two public parsers."""
    from Scripts.documentation_report import parser
    from utils.ablation.configuration import parser as ablation

    for cli in (parser(check=True), ablation()):
        before = cli.format_help()
        actions = json.loads(snapshot(cli))["parser"]["actions"]
        assert [item["flags"] for item in actions] == [action.option_strings for action in cli._actions]
        assert [item["help"] for item in actions] == [action.help for action in cli._actions]
        assert [item["default"] for item in actions] == [action.default for action in cli._actions]
        assert any(len(item["flags"]) > 1 and item["action"] == "argparse.BooleanOptionalAction" for item in actions)
        assert cli.format_help() == before


@pytest.mark.parametrize("converter", [int, float])
def test_registry_key_cannot_hide_a_converter_change(converter: type) -> None:
    """Reject an unresolved shared registry name even when both factories are valid."""
    cli = argparse.ArgumentParser(prog="fixture")
    cli.register("type", "count", converter)
    cli.add_argument("--count", type="count")
    with pytest.raises(ValueError, match="registered converter"):
        snapshot(cli)


def test_opaque_help_is_never_copied() -> None:
    """Refuse opaque help without triggering an object copy during serialization."""

    class Probe:
        """Detect unsafe attempts to materialize an unsupported help value."""

        def __deepcopy__(self, memo: object) -> object:
            """Fail immediately if inspection dispatches a custom copying hook."""
            raise AssertionError("unexpected deep copy")

    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument("--mode")
    setattr(action, "help", Probe())
    with pytest.raises(ValueError, match="plain parser text"):
        snapshot(cli)


@pytest.mark.parametrize("key", [int, None])
def test_nested_converter_overrides_change_snapshot(key: type | None) -> None:
    """Track effective converters when a child overrides a callable or implicit type key."""
    cli = argparse.ArgumentParser(prog="fixture")
    child = cli.add_subparsers().add_parser("nested")
    child.register("type", key, int)
    if key is None:
        child.add_argument("--count")
    else:
        child.add_argument("--count", type=key)
    initial = snapshot(cli)
    assert type(cli.parse_args(["nested", "--count", "3"]).count) is int
    child.register("type", key, float)
    assert type(cli.parse_args(["nested", "--count", "3"]).count) is float
    with pytest.raises(ValueError, match="metadata differs"):
        verify_snapshot(cli, initial)


def _never_run(field: object, text: str) -> int:
    """Fail if the snapshot invokes a bound converter."""
    raise AssertionError("converter executed")


def test_scheduling_bindings() -> None:
    """Capture every bound classifier setting without changing scheduling or native help."""
    from utils import hpo_controls

    cli = argparse.ArgumentParser(prog="fixture")
    hpo_controls.add_arguments(cli)
    before = cli.format_help()
    actions = json.loads(snapshot(cli))["parser"]["actions"]
    bound = [item for item in actions if item["converter"]]
    assert len(bound) == 6
    for item in bound:
        field = item["dest"]
        name = "_parse_override" if field in hpo_controls.MAP_FIELDS else "_parse_count"
        assert item["converter"] == item["effective_converter"] == f"partial(utils.hpo_controls.{name}, '{field}')"
    assert cli.format_help() == before
    assert cli.parse_args(["--classifier-workers", "2"]).classifier_workers == 2


def test_bound_converter_freshness() -> None:
    """Reject changed fields, functions and effective registry overrides even when flags are unchanged."""
    from utils.hpo_controls import _parse_count

    cli = argparse.ArgumentParser(prog="fixture")
    original = partial(_never_run, "workers")
    action = cli.add_argument("--workers", type=original)
    expected = snapshot(cli)
    for other in (partial(_never_run, "threads"), partial(_parse_count, "workers")):
        action.type = other
        with pytest.raises(ValueError, match="metadata differs"):
            verify_snapshot(cli, expected)
    action.type = original
    cli.register("type", original, partial(_never_run, "threads"))
    with pytest.raises(ValueError, match="metadata differs"):
        verify_snapshot(cli, expected)


def test_unsupported_converter_bindings() -> None:
    """Fail closed on unknown state or keys that cannot identify a scheduling field."""
    cli = argparse.ArgumentParser(prog="fixture")
    action = cli.add_argument("--workers")

    def local(field: str, text: str) -> str:
        """Represent a converter with no stable module binding."""
        return text

    for converter in (
        partial(_never_run),
        partial(_never_run, object()),
        partial(_never_run, "bad\nkey"),
        partial(_never_run, "workers", "extra"),
        partial(_never_run, field="workers"),
        partial(local, "workers"),
    ):
        action.type = converter
        with pytest.raises(ValueError):
            snapshot(cli)
