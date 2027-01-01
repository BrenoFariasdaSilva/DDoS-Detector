"""Build dataset conversion arguments without loading the worker."""

import argparse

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
