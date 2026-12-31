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
    from Scripts.documentation_regressions import Regression
    from Scripts.documentation_totals import Detail, Summary


class Options(NamedTuple):
    """Separate output controls from the input snapshot and optional mapping file."""

    format: str = "text"
    details: bool = True
    limit: int = 0
    revision: str | None = None
    mappings: str | None = None
    base: str | None = None
    base_mappings: str | None = None


def parser(*, check: bool = False) -> argparse.ArgumentParser:
    """Build the offline help surface without importing YAML or any inventory parser."""
    command = argparse.ArgumentParser(
        prog="make check-docstrings" if check else "python -B -m Scripts.documentation_report",
        description=(
            "Compare documentation against the merge base and report regressions on stdout."
            if check
            else "Read the tracked checkout and report documentation gaps on stdout."
        ),
        epilog=(
            "Pass options inside ARGS. Example: make check-docstrings ARGS='--format json --limit 10'. "
            "Explicit options override documentation keys in selected YAML, then defaults. "
            "Use base_mappings for --base-mappings. Exit 0 for no regressions, 1 for regressions, 2 for errors."
            if check
            else (
                "Explicit options override the same keys under documentation in the selected YAML, then defaults. "
                "Paths are relative to the current repository root. Example: %(prog)s --format json --limit 10. "
                "Use %(prog)s --base $(git rev-parse origin/main) to check regressions only. "
                "Use base_mappings for --base-mappings in YAML. No checkout or fetch is performed. "
                "Exit 0 for no mechanical gaps (no regressions with --base), 1 for findings, "
                "2 for invalid inputs. Semantic review remains manual."
            )
        ),
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    command.add_argument("--config", type=Path, help="Read the documentation section of this YAML file only if given.")
    command.add_argument("--format", choices=["text", "json"], help="Output encoding (default text).")
    command.add_argument(
        "--details", action=argparse.BooleanOptionalAction, help="Include site diagnostics (boolean, default true)."
    )
    command.add_argument(
        "--limit", type=int, help="Maximum displayed diagnostics, integer 0 or higher (default 0 for all)."
    )
    command.add_argument("--revision", help="Analyze a local commit by full hexadecimal SHA instead of the checkout.")
    command.add_argument("--mappings", help="Read reviewed JSON lines for this snapshot (default no mappings).")
    command.add_argument(
        "--base",
        help=(
            "Compare with the unique merge base of this full local commit SHA and HEAD or --revision. "
            "Requires complete history. "
            + ("Default: local origin/main." if check else "Omit for the full report.")
        ),
    )
    command.add_argument(
        "--base-mappings",
        help="Path to reviewed JSON lines for the merge base only (default none)."
        + ("" if check else " Requires --base."),
    )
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
            if key in {"revision", "base"} and re.fullmatch("[a-fA-F0-9]{40}", value):
                continue
            if key in {"mappings", "base_mappings"} and value.strip():
                continue
        raise ValueError(f"invalid documentation option {key}")


def options(args: argparse.Namespace, *, check: bool = False) -> Options:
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
    settings = Options(**(selected | overrides))
    if check and not settings.base:
        from Scripts.documentation_history import main_tip

        settings = settings._replace(base=main_tip(Path.cwd()))
    if settings.base_mappings and not settings.base:
        raise ValueError("base_mappings requires a comparison base")
    return settings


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


def _comparison(report: "Summary", base: str, changes: Sequence["Regression"], settings: Options) -> str:
    """Render only regressions while retaining the untruncated count and comparison revisions."""
    shown = changes[: settings.limit or None] if settings.details else ()
    if settings.format == "json":
        return json.dumps(
            {
                "revision": report.revision,
                "merge_base": base,
                "regressions": len(changes),
                "diagnostics": [dict(item._asdict(), identity=item.identity._asdict()) for item in shown],
            },
            sort_keys=True,
        )
    lines = [f"revision={report.revision} merge_base={base} regressions={len(changes)} diagnostics_shown={len(shown)}"]
    for item in shown:
        key = item.identity
        lines.append(
            f"{item.revision} {key.path}:{item.line}:{item.column} {key.language} {key.program} "
            f"{key.kind} {key.name} #{key.ordinal} — {item.code}: {item.message}"
        )
    return "\n".join(lines)


def _snapshot(revision: str | None, mappings: str | None) -> "Summary":
    """Read one local inventory and its explicit mapping file, checking the resolved revision."""
    from Scripts.documentation_totals import summarize
    from Scripts.language_inventory import language_inventory

    content = Path(mappings).read_text(encoding="utf-8") if mappings else ""
    inventory = language_inventory(Path.cwd(), revision)
    if revision and inventory.revision != revision.lower():
        raise ValueError("expected a full local commit SHA")
    return summarize(inventory, content)


def main(argv: Sequence[str] | None = None, *, check: bool = False) -> int:
    """Print a snapshot report or compare against the selected base.

    Pass check for the Make interface to default to the local origin/main tip.
    Return 0 for success or 1 for findings. Invalid inputs exit with status 2.
    """
    command = parser(check=check)
    args = command.parse_args(argv)
    try:
        settings = options(args, check=check)
        if settings.base:
            from Scripts.documentation_history import merge_base
            from Scripts.documentation_regressions import regressions

            common = merge_base(Path.cwd(), settings.base, settings.revision)
            before = _snapshot(common, settings.base_mappings)
            report = _snapshot(settings.revision, settings.mappings)
            changes = regressions(before, report)
            print(_comparison(report, common, changes, settings))
            return int(bool(changes))
        report = _snapshot(settings.revision, settings.mappings)
    except (ImportError, OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as error:
        command.error(str(error))
    print(render(report, settings))
    totals = report.totals
    return int(bool(totals.missing or totals.flagged or totals.inaccurate or totals.blocked))


if __name__ == "__main__":
    raise SystemExit(main())
