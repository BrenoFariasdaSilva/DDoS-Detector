"""Declare the read-only Linux memory probe without loading process adapters."""

import argparse


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Return a fresh parser using the invoked program name unless prog overrides it."""
    parser = argparse.ArgumentParser(prog=prog, description="Read one Stacking process memory sample on Linux")
    parser.add_argument("id", type=int, help="Linux PID or thread ID")
    parser.add_argument("--tgid", type=int, required=True, help="Verified process leader")
    parser.add_argument("--started", type=float, required=True, help="Expected psutil creation timestamp in seconds")
    parser.add_argument("--threshold-percent", type=float, default=90.0, help="Pressure threshold for illustration")
    parser.add_argument("--json", action="store_true", help="Print raw bytes and source-specific fields")
    return parser
