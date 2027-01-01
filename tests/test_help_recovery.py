"""Check published recovery notes against parser actions and effective policy."""

import argparse
from pathlib import Path
from typing import Any

import pytest

from Scripts.help_arguments import render_arguments
from Scripts.help_recovery import recovery_notes
from Scripts.parser_metadata import snapshot
from utils.boot_policy import resolve_boot_policy
from utils.oom_policy import add_oom_recovery_arguments, resolve_restart_policy
from utils.provenance_options import resolve


@pytest.fixture
def parser() -> argparse.ArgumentParser:
    """Build only the shared production arguments without launch or configuration I/O."""
    cli = argparse.ArgumentParser(prog="fixture", add_help=False, allow_abbrev=False)
    add_oom_recovery_arguments(cli)
    return cli


def test_recovery_section(parser: argparse.ArgumentParser) -> None:
    """Require coverage for every shared switch, both conflicts and both YAML scopes."""
    notes = recovery_notes("main")
    text = render_arguments(parser, snapshot(parser), notes)
    assert text == render_arguments(parser, snapshot(parser), recovery_notes("main"))
    assert "At most one of --enable-provenance, --disable-provenance" in text
    assert "At most one of --auto-restart-on-oom, --no-auto-restart-on-oom" in text
    assert len(notes) == 11
    for key in (
        "enabled",
        "max_restart_attempts",
        "restart_delay_seconds",
        "backoff_factor",
        "max_restart_delay_seconds",
    ):
        assert f"main.oom_recovery.{key} or execution.oom_recovery.{key}" in text
    assert "main.boot_recovery.policy or execution.boot_recovery.policy" in text
    assert "CLI overrides main, then execution" in text
    for key in ("enabled", "policy", "directory"):
        assert f"YAML: provenance.{key}" in text


def test_effective_defaults(parser: argparse.ArgumentParser, tmp_path, monkeypatch) -> None:
    """Compare effective notes with missing YAML and distinguish defaults from parser sentinels."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    args = parser.parse_args([])
    boot = resolve_boot_policy({}, "main", args)
    oom = resolve_restart_policy({}, "main", args)
    provenance = resolve({}, args)
    defaults = {note.key[0]: note.default for note in recovery_notes("main")}
    assert defaults["--boot-recovery"] == boot.policy == "auto"
    assert boot.requested(oom) and oom.enabled and provenance.enabled
    assert defaults["--oom-max-restart-attempts"] == str(oom.max_restart_attempts)
    assert defaults["--oom-restart-delay"] == f"{oom.restart_delay_seconds:g} seconds"
    assert defaults["--oom-restart-max-delay"] == f"{oom.max_restart_delay_seconds:g} seconds"
    assert defaults["--oom-restart-backoff-factor"] == f"{oom.backoff_factor:g}"
    assert defaults["--provenance-policy"] == provenance.policy
    assert defaults["--provenance-dir"] == "~/" + provenance.directory.relative_to(tmp_path).as_posix()
    assert not provenance.directory.exists()


def test_recovery_priority(parser: argparse.ArgumentParser) -> None:
    """Exercise script overrides, explicit zero and false, and contradictory boot controls."""
    config = {
        "execution": {"oom_recovery": {"max_restart_attempts": 2}, "boot_recovery": {"policy": "auto"}},
        "main": {"oom_recovery": {"max_restart_attempts": 4}, "boot_recovery": {"policy": "enabled"}},
        "provenance": {"enabled": True, "policy": "strict"},
    }
    assert resolve_restart_policy(config, "main").max_restart_attempts == 4
    assert resolve_boot_policy(config, "main").policy == "enabled"
    args = parser.parse_args(
        [
            "--boot-recovery=disabled",
            "--no-auto-restart-on-oom",
            "--oom-max-restart-attempts=0",
            "--disable-provenance",
            "--provenance-policy=compatibility",
        ]
    )
    oom = resolve_restart_policy(config, "main", args)
    boot = resolve_boot_policy(config, "main", args)
    assert not oom.enabled and oom.max_restart_attempts == 0
    assert not boot.requested(oom)
    with pytest.raises(ValueError, match="cannot be disabled"):
        boot.requested(resolve_restart_policy(config, "main"))
    settings = resolve(config, args)
    assert not settings.enabled and settings.policy == "compatibility"


def test_recovery_drift(parser: argparse.ArgumentParser) -> None:
    """Reject lost notes, new options, stale snapshots and incompatible script precedence."""
    previous = snapshot(parser)
    notes = recovery_notes("main")
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(parser, previous, notes[:-1])
    parser.add_argument("--new-control")
    with pytest.raises(ValueError, match="metadata differs"):
        render_arguments(parser, previous, notes)
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(parser, snapshot(parser), notes)
    with pytest.raises(ValueError, match="standard recovery precedence"):
        recovery_notes("stacking")


def test_stacking_policy_layers(parser: argparse.ArgumentParser) -> None:
    """Compare shared, legacy, nested and explicit retry controls, including a zero budget and delay."""
    from utils.oom_policy import RestartPolicy, apply_oom_cli_overrides

    shared = {"enabled": False, "max_restart_attempts": 7, "restart_delay_seconds": 12}
    legacy = {"auto_restart_on_oom": False, "oom_max_restart_attempts": 5}
    config: dict[str, Any] = {"execution": {"oom_recovery": shared}}
    assert resolve_restart_policy(config, "main").enabled is False
    assert resolve_restart_policy(config, "stacking") == RestartPolicy(max_restart_attempts=7, restart_delay_seconds=12)
    config["stacking"] = legacy
    assert resolve_restart_policy(config, "stacking") == RestartPolicy(False, 5, 12)
    config["stacking"]["oom_recovery"] = {"enabled": True, "max_restart_attempts": 2, "backoff_factor": 3}
    policy = resolve_restart_policy(config, "stacking")
    assert policy == RestartPolicy(True, 2, 12, 3)
    assert policy.delay_for(2) == 36
    args = parser.parse_args(
        [
            "--no-auto-restart-on-oom",
            "--oom-max-restart-attempts=1",
            "--oom-max-restart-attempts=0",
            "--oom-restart-delay=0",
            "--oom-restart-backoff-factor=1",
            "--oom-restart-max-delay=0",
        ]
    )
    early = resolve_restart_policy(config, "stacking", args)
    assert early == RestartPolicy(False, 0, 0, 1, 0)
    apply_oom_cli_overrides(config, "stacking", args)
    assert resolve_restart_policy(config, "stacking") == early
    assert config["execution"]["oom_recovery"] == {
        "enabled": False,
        "max_restart_attempts": 7,
        "restart_delay_seconds": 12,
    }


def test_stacking_boot_and_provenance(parser: argparse.ArgumentParser, tmp_path: Path) -> None:
    """Reject contradictory boot preferences and preserve strict artifact policy when recording is disabled."""
    config = {
        "execution": {"boot_recovery": {"policy": "disabled"}},
        "stacking": {"boot_recovery": {"policy": "auto"}},
        "provenance": {"enabled": True, "policy": "compatibility"},
    }
    oom = resolve_restart_policy(config, "stacking")
    assert resolve_boot_policy(config, "stacking").requested(oom)
    directory = tmp_path / "optional records"
    args = parser.parse_args(
        [
            "--boot-recovery=disabled",
            "--disable-provenance",
            "--provenance-policy=strict",
            "--provenance-dir",
            str(directory),
        ]
    )
    with pytest.raises(ValueError, match="cannot be disabled"):
        resolve_boot_policy(config, "stacking", args).requested(oom)
    explicit = parser.parse_args(["--boot-recovery=enabled", "--no-auto-restart-on-oom"])
    assert resolve_boot_policy(config, "stacking", explicit).requested(
        resolve_restart_policy(config, "stacking", explicit)
    )
    settings = resolve(config, args)
    assert settings.policy == "strict" and not settings.enabled
    assert settings.directory == directory and not directory.exists()


def test_stacking_recovery_notes(parser: argparse.ArgumentParser) -> None:
    """Check all delegated declarations and distinguish legacy Stacking controls from the shared retry keys."""
    from Scripts.help_recovery import stacking_recovery_notes

    expected = snapshot(parser)
    notes = stacking_recovery_notes()
    assert len(notes) == len(parser._actions) == 11
    assert [note.key for note in notes] == [(action.option_strings[0],) for action in parser._actions]
    text = render_arguments(parser, expected, notes)
    assert text == render_arguments(parser, expected, stacking_recovery_notes())
    for detail in (
        "stacking.boot_recovery.policy",
        "execution.boot_recovery.policy",
        "stacking.auto_restart_on_oom",
        "stacking.oom_max_restart_attempts",
        "Stacking ignores execution.oom_recovery.enabled",
        "Boot has a separate attempt budget",
        "even when recording is disabled",
        "stacking.oom_recovery.enabled",
        "execution.oom_recovery.enabled",
        "stacking.oom_recovery.max_restart_attempts",
        "execution.oom_recovery.max_restart_attempts",
        "stacking.oom_recovery.restart_delay_seconds",
        "stacking.oom_recovery.backoff_factor",
        "stacking.oom_recovery.max_restart_delay_seconds",
        "provenance.enabled",
        "provenance.directory",
        "provenance.policy",
        "At most one of --auto-restart-on-oom, --no-auto-restart-on-oom",
    ):
        assert detail in text
    defaults = {note.key[0]: note.default for note in notes}
    policy = resolve_restart_policy({}, "stacking")
    assert policy.enabled and defaults["--boot-recovery"] == resolve_boot_policy({}, "stacking").policy
    assert defaults["--oom-max-restart-attempts"] == str(policy.max_restart_attempts)
    assert defaults["--oom-restart-delay"] == f"{policy.restart_delay_seconds:g} seconds"
    assert defaults["--oom-restart-backoff-factor"] == f"{policy.backoff_factor:g}"
    assert defaults["--oom-restart-max-delay"] == f"{policy.max_restart_delay_seconds:g} seconds"
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
