"""Report first-party contract gaps without executing discovered code or changing files.

Run python -B -m Scripts.documentation_report from the repository root.
Install the development dependencies for analysis. Help needs only Python.
"""

import argparse
from pathlib import Path
import re
from typing import NamedTuple


class Options(NamedTuple):
    """Separate output controls from the input snapshot and optional mapping file."""

    format: str = "text"
    details: bool = True
    limit: int = 0
    revision: str | None = None
    mappings: str | None = None


def parser() -> argparse.ArgumentParser:
    """Build the offline help surface without importing YAML or any inventory parser."""
    command = argparse.ArgumentParser(
        prog="python -B -m Scripts.documentation_report",
        description="Read the tracked checkout and report documentation gaps on stdout.",
        epilog=(
            "Explicit options override the same keys under documentation in the selected YAML, then defaults. "
            "Paths are relative to the current repository root. Example: %(prog)s --format json --limit 10. "
            "Exit 0 for no mechanical gaps, 1 for gaps, 2 for invalid inputs. Semantic review remains manual."
        ),
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    command.add_argument("--config", type=Path, help="Read the documentation section of this YAML file only if given.")
    command.add_argument("--format", choices=["text", "json"], help="Output encoding (default text).")
    command.add_argument(
        "--details", action=argparse.BooleanOptionalAction, help="Include site diagnostics (boolean, default true)."
    )
    command.add_argument("--limit", type=int, help="Maximum reported sites, integer 0 or higher (default 0 for all).")
    command.add_argument("--revision", help="Analyze a local commit by full hexadecimal SHA instead of the checkout.")
    command.add_argument("--mappings", help="Read reviewed JSON lines for this snapshot (default no mappings).")
    return command


def _validate(values: dict[str, object]) -> None:
    """Check every supplied layer, rejecting implicit nulls and booleans used as integers."""
    for key, value in values.items():
        if key == "details" and type(value) is bool:
            continue
        if key == "limit" and type(value) is int and value >= 0:
            continue
        if isinstance(value, str):
            if key == "format" and value in {"text", "json"}:
                continue
            if key == "revision" and re.fullmatch("[a-fA-F0-9]{40}", value):
                continue
            if key == "mappings" and value.strip():
                continue
        raise ValueError(f"invalid documentation option {key}")


def options(args: argparse.Namespace) -> Options:
    """Apply explicit command-line values over a selected profile, preserving false and zero."""
    overrides = vars(args).copy()
    path = overrides.pop("config", None)
    selected = {}
    if path is not None:
        import yaml

        from utils.demo_profile import ProfileLoader

        try:
            config = yaml.load(path.read_text(encoding="utf-8"), Loader=ProfileLoader)
        except (ValueError, yaml.YAMLError):
            raise ValueError("invalid or duplicate YAML settings") from None
        if not isinstance(config, dict) or not isinstance(config.get("documentation"), dict):
            raise ValueError("expected a documentation mapping in the selected YAML")
        selected = config["documentation"]
        _validate(selected)
    _validate(overrides)
    return Options(**(selected | overrides))
