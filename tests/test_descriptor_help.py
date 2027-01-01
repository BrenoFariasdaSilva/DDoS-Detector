"""Verify offline descriptor declarations without loading the analysis runtime."""

import argparse
from dataclasses import replace
from hashlib import sha256

import pytest

from Scripts import help_descriptor
from Scripts.help_arguments import render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils import descriptor_cli


def parser(prog: str, *, help_enabled: bool = False) -> argparse.ArgumentParser:
    """Verify the production factory uses the requested program and help mode."""
    cli = descriptor_cli.parser(prog, help_enabled=help_enabled)
    assert cli.prog == prog and cli.add_help is help_enabled
    return cli


def options() -> Arguments:
    """Check that discovery adds only the historical heading to the help-enabled parser."""
    cli = parser("dataset_descriptor.py", help_enabled=True)
    cli.description = "Dataset descriptor options"
    published = help_descriptor.options()
    assert published.snapshot == snapshot(cli)
    return published


def test_descriptor_parity() -> None:
    """Match the independently captured worker snapshot and preserve ignored unknown tokens."""
    cli = parser("dataset_descriptor.py")
    original = "ebd21c64f5f8fccdc3a38c03365c9aee62e40c0d4d2b0cc54812511184d0d9b2"
    assert sha256(snapshot(cli).encode()).hexdigest() == original
    args, extra = cli.parse_known_args(["--unknown", "file", "--conf=custom.yml", "--no-dataset-tsne"])
    assert extra == ["--unknown", "file"]
    assert args.config == "custom.yml" and args.dataset_tsne is False
    assert cli.parse_known_args(["-h", "--help"])[1] == ["-h", "--help"]


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_descriptor_discovery(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Enable help only for discovery and retain the exclusive memory group."""
    cli = parser("dataset_descriptor.py", help_enabled=True)
    with pytest.raises(SystemExit) as result:
        cli.parse_args([flag])
    assert result.value.code == 0
    assert capsys.readouterr() == (cli.format_help(), "")
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["--low-memory", "--no-low-memory"])
    assert error.value.code == 2


def test_descriptor_notes(capsys: pytest.CaptureFixture[str]) -> None:
    """Keep every worker option and both help spellings connected to effective behavior."""
    arguments = options()
    page = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
    assert len(arguments.notes) == len(arguments.parser._actions) == 43
    assert sum(len(action.option_strings) for action in arguments.parser._actions) == 44
    assert capsys.readouterr() == ("", "")
    for phrase in (
        "At most one of --low-memory, --no-low-memory",
        "dataset_descriptor.datasets then top-level datasets",
        "dataset_descriptor.dataset_labels",
        "dataset_descriptor.process_name",
        "dataset_descriptor.oom_recovery.enabled",
        "dataset_descriptor.boot_recovery.policy",
        "provenance.enabled",
        "does not branch on this setting",
        "Projection-only retry",
        "Integer >= 256 MiB",
        "Integer >= 32 rows",
        "Integer >= 251",
        "relative variance tolerance is 5 percent",
        "150000 rows",
        "Per-file projections remain eligible",
    ):
        assert phrase in page
    again = options()
    assert render_arguments(again.parser, again.snapshot, again.notes) == page


def test_descriptor_drift() -> None:
    """Fail closed on missing guidance, blank semantics or changed option declarations."""
    arguments = options()
    cli, expected, notes = arguments.parser, arguments.snapshot, arguments.notes
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(cli, expected, notes[1:])
    with pytest.raises(ValueError, match="missing argument detail"):
        render_arguments(cli, expected, (replace(notes[0], values=" "), *notes[1:]))
    cli.add_argument("--unexpected")
    with pytest.raises(ValueError):
        render_arguments(cli, expected, notes)


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_descriptor_supervisor_help(
    flag: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check the supervisor exits before handshake or config reads, even with mixed arguments."""
    import sys

    from utils.oom_supervisor import maybe_supervise

    monkeypatch.setattr(sys, "argv", ["dataset_descriptor.py", "--config", "missing.yaml", flag])
    with pytest.raises(SystemExit) as stopped:
        maybe_supervise(sys.argv[0], "dataset_descriptor")
    assert stopped.value.code == 0
    arguments = options()
    expected = arguments.parser.format_help() + "\nArgument details\n" + help_descriptor.section(arguments) + "\n"
    assert capsys.readouterr() == (expected, "")
