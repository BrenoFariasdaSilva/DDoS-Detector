"""Verify conversion help against the original parser contract."""

import argparse
from hashlib import sha256

import pytest

from Scripts import help_converter
from Scripts.help_arguments import render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils import converter_cli


def parser(prog: str = "dataset_converter.py") -> argparse.ArgumentParser:
    """Require the worker to expose the same actions as the standalone help command."""
    cli = converter_cli.parser(prog)
    assert snapshot(cli) == help_converter.options().snapshot
    return cli


def test_original_declarations() -> None:
    """Restore only corrected descriptions and require exact parity for every other field."""
    cli = parser("dataset_converter.py")
    legacy = {
        "input": "Input path (file or directory). If not provided, uses ./Input",
        "output": "Output directory. If not provided, uses ./Converted",
        "formats": (
            "Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, all formats are"
            " produced"
        ),
        "input_file_formats": (
            "Comma-separated input formats to discover (arff,csv,parquet,txt). If not provided, uses config"
        ),
        "output_file_formats": (
            "Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, uses config"
        ),
    }
    for action in cli._actions:
        if action.dest in legacy:
            action.help = legacy.pop(action.dest)
    assert not legacy
    actual = snapshot(cli)
    assert sha256(actual.encode()).hexdigest() == "afc98620ee5b350b28354502c48cdd639adcb055cfa0cca0fbf8b9293e0f046e"


def test_repeated_and_abbreviated_options() -> None:
    """Keep last-value semantics, unambiguous abbreviations and output override priority inputs."""
    cli = parser("dataset_converter.py")
    args = cli.parse_args(["--conf=first", "--config=second", "-f", "txt", "--formats=csv", "--output-file-f=arff"])
    assert (args.config, args.formats, args.output_file_formats) == ("second", "csv", "arff")
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["--in", "source"])
    assert error.value.code == 2


def options(cli: argparse.ArgumentParser) -> Arguments:
    """Check that the published notes describe a fresh worker parser exactly."""
    published = help_converter.options()
    assert help_converter.section(published) == render_arguments(cli, snapshot(cli), published.notes)
    return published


def test_converter_notes(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify deterministic rendering with all conversion and inherited options."""
    arguments = options(parser("dataset_converter.py"))
    page = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
    assert len(arguments.notes) == 22
    assert page == render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
    assert capsys.readouterr() == ("", "")
    assert "./Input" not in page
    for text in (
        "dataset_converter.datasets",
        "dataset_converter.output_directory",
        "in-place",
        "Relative destinations start under the input directory",
        "Subdirectories are preserved",
        "pcap, stats",
        "dataset_converter.output_file_formats",
        "override --formats",
        "Low memory enabled",
        "Passing both switches fails",
        "dataset_converter.oom_recovery.enabled",
        "dataset_converter.boot_recovery.policy",
        "provenance.enabled",
        "dataset_converter.process_name",
        "unambiguous long option prefixes",
    ):
        assert text in page


def test_converter_drift() -> None:
    """Fail closed for deleted annotations and newly introduced parser switches."""
    arguments = options(parser("dataset_converter.py"))
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(arguments.parser, arguments.snapshot, arguments.notes[:-1])
    arguments.parser.add_argument("--unexpected")
    with pytest.raises(ValueError):
        render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
