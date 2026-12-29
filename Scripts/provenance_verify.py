"""Read-only verification of local manifest integrity and attempt completion."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

import yaml

from utils.provenance_options import add_consumer_arguments, resolve
from utils.provenance_store import verify


def main(argv: list[str] | None = None) -> int:
    """Report aggregate counts only. Never load experiments or print private records."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "Compatibility reports missing evidence as unknown. Strict requires linked records, complete evidence and"
            " input/output digests."
        ),
    )
    parser.add_argument("--config", type=Path, help="YAML profile (default config.yaml if present)")
    add_consumer_arguments(parser)
    args = parser.parse_args(argv)
    try:
        path = args.config or Path("config.yaml")
        config = None
        if args.config is not None or path.exists():
            with path.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
        if config is not None and not isinstance(config, dict):
            raise ValueError("Expected YAML mapping")
        settings = resolve(config or {}, args)
        directory = settings.directory.expanduser()
    except (ValueError, RuntimeError, OSError, yaml.YAMLError):
        print("Invalid or unreadable provenance configuration", file=sys.stderr)
        return 2
    if os.name != "posix":
        print("Manifest verification requires POSIX", file=sys.stderr)
        return 1
    try:
        summary = verify(directory, settings.policy)
    except (ValueError, OSError) as error:
        # Only fixed store diagnostics are safe. OS errors can include personal paths.
        detail = str(error) if isinstance(error, ValueError) else "Cannot read evidence safely"
        print(f"Provenance verification failed. {detail}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


def make_main() -> int:
    """Parse Make's literal ARGS once without evaluating any shell expressions."""
    try:
        args = shlex.split(os.environ.get("ARGS", ""))
    except ValueError:
        print("Invalid quoting in ARGS", file=sys.stderr)
        return 2
    return main(args)


if __name__ == "__main__":
    raise SystemExit(main())
