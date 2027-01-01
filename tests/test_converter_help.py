"""Stage the converter parser for parity checks before runtime integration."""

import argparse
from hashlib import sha256

import pytest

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
    cli.add_argument("-i", "--input", type=str, help="Input path (file or directory). If not provided, uses ./Input")
    cli.add_argument("-o", "--output", type=str, help="Output directory. If not provided, uses ./Converted")
    cli.add_argument(
        "-f",
        "--formats",
        type=str,
        help=(
            "Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, all formats are"
            " produced"
        ),
    )
    cli.add_argument(
        "--input-file-formats",
        type=str,
        help="Comma-separated input formats to discover (arff,csv,parquet,txt). If not provided, uses config",
    )
    cli.add_argument(
        "--output-file-formats",
        type=str,
        help="Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, uses config",
    )
    cli.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    cli.add_argument("--low-memory", dest="low_memory", action="store_true", help="Enable low memory mode")
    cli.add_argument("--no-low-memory", dest="no_low_memory", action="store_true", help="Disable low memory mode")
    return cli


def test_original_declarations() -> None:
    """Require exact parity with the characterization digest before revising native descriptions."""
    actual = snapshot(parser("dataset_converter.py"))
    assert sha256(actual.encode()).hexdigest() == "afc98620ee5b350b28354502c48cdd639adcb055cfa0cca0fbf8b9293e0f046e"


def test_repeated_and_abbreviated_options() -> None:
    """Keep last-value semantics, unambiguous abbreviations and output override priority inputs."""
    cli = parser("dataset_converter.py")
    args = cli.parse_args(["--conf=first", "--config=second", "-f", "txt", "--formats=csv", "--output-file-f=arff"])
    assert (args.config, args.formats, args.output_file_formats) == ("second", "csv", "arff")
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["--in", "source"])
    assert error.value.code == 2
