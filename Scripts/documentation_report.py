"""Report first-party contract gaps without executing discovered code or changing files.

Run python -B -m Scripts.documentation_report from the repository root.
Install the development dependencies for analysis. Help needs only Python.
"""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from Scripts.documentation_totals import Detail, Summary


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


def _problems(detail: "Detail") -> list[str]:
    """Return actionable findings once, retaining the reader's parameter diagnostics."""
    messages = [f"{code}: {message}" for code, message in detail.findings]
    if detail.mode == "missing" and not messages:
        messages.append("missing: provide an adjacent or mapped contract")
    if detail.review and detail.review.decision in {"blocked", "inaccurate"}:
        messages.append(f"{detail.review.decision}: {detail.review.reference}")
    return messages


def render(report: "Summary", settings: Options) -> str:
    """Apply display limits only to diagnostics, preserving totals and the status decision."""
    sites = []
    lines = []
    if settings.details:
        for detail in report.details:
            messages = _problems(detail)
            if not messages:
                continue
            key = detail.identity
            sites.append(dict(key._asdict(), line=detail.line, column=detail.column, problems=messages))
            lines.append(
                f"{key.path}:{detail.line}:{detail.column} {key.language} {key.program} "
                f"{key.kind} {key.name} #{key.ordinal} — "
                + " | ".join(messages)
            )
            if len(sites) == settings.limit:
                break
    groups = {"All": report.totals, **report.languages}
    if settings.format == "json":
        return json.dumps(
            {
                "revision": report.revision,
                "totals": report.totals._asdict(),
                "languages": {key: value._asdict() for key, value in report.languages.items()},
                "excluded": report.excluded,
                "exclusions": report.exclusions if settings.details else {},
                "diagnostics": sites,
            },
            sort_keys=True,
        )
    headers = [f"revision={report.revision} excluded={report.excluded} diagnostics_shown={len(sites)}"]
    for name, counts in groups.items():
        headers.append(name + " " + " ".join(f"{key}={value}" for key, value in counts._asdict().items()))
    if settings.details:
        lines.extend(f"excluded {path} — {reason}" for path, reason in report.exclusions.items())
    return "\n".join(headers + lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the static report and distinguish incomplete coverage from invalid inputs."""
    command = parser()
    args = command.parse_args(argv)
    try:
        settings = options(args)
        from Scripts.documentation_totals import summarize
        from Scripts.language_inventory import language_inventory

        mappings = Path(settings.mappings).read_text(encoding="utf-8") if settings.mappings else ""
        inventory = language_inventory(Path.cwd(), settings.revision)
        report = summarize(inventory, mappings)
    except (ImportError, OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as error:
        command.error(str(error))
    print(render(report, settings))
    totals = report.totals
    return int(bool(totals.missing or totals.flagged or totals.inaccurate or totals.blocked))


if __name__ == "__main__":
    raise SystemExit(main())
