"""Declare bot notification options independently of credentials and delivery clients."""

import argparse


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build a fresh parser using the invoked name unless prog is supplied."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Inspect Telegram CLI usage; send a test only by explicit request."
    )
    parser.add_argument("--send-test", action="store_true", help="durably queue a real Telegram test notification")
    return parser
