"""Build the baseline evaluation parser without importing the experimental pipeline."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Return a new parser using the native program name unless a display name is supplied."""
    cli = argparse.ArgumentParser(
        prog=prog, description="Modular DDoS detection evaluation framework", allow_abbrev=False
    )
    cli.add_argument("--process-name", help="Process title displayed by htop and similar tools")
    cli.add_argument("--config", help="YAML configuration for classification, provenance, OOM and Telegram")
    cli.add_argument("--target-column", help="Override dataset.target_column")
    add_oom_recovery_arguments(cli)
    return cli
