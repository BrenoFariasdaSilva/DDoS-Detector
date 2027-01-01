"""Stage the converter parser for parity checks before runtime integration."""

import argparse
from hashlib import sha256

import pytest

from Scripts.help_arguments import render_arguments
from Scripts.help_converter import conversion_notes
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.oom_policy import add_oom_recovery_arguments


def parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build conversion arguments without importing the worker or reading configuration."""
    cli = argparse.ArgumentParser(
        prog=prog, description="Multi-Format Dataset Converter: convert ARFF/CSV/Parquet/TXT datasets"
    )
    cli.add_argument("--config", default=None, help="Path to YAML configuration")
    add_oom_recovery_arguments(cli)
    cli.add_argument("--process-name", type=str, default=None, help="Process title displayed by htop and similar tools")
    cli.add_argument("-i", "--input", type=str, help="Input file or directory instead of configured dataset paths")
    cli.add_argument("-o", "--output", type=str, help="Output directory or in-place to write beside each source")
    cli.add_argument(
        "-f",
        "--formats",
        type=str,
        help="Fallback output formats when no supported configured formats apply",
    )
    cli.add_argument(
        "--input-file-formats",
        type=str,
        help="Comma-separated input formats for discovery, including pcap and stats",
    )
    cli.add_argument(
        "--output-file-formats",
        type=str,
        help="Override configured output formats with a comma-separated list",
    )
    cli.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    cli.add_argument("--low-memory", dest="low_memory", action="store_true", help="Enable low memory mode")
    cli.add_argument("--no-low-memory", dest="no_low_memory", action="store_true", help="Disable low memory mode")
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
    """Connect the staged parser to the reviewed notes for offline verification."""
    return Arguments(cli, snapshot(cli), conversion_notes())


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
