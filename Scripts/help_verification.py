"""Coordinate local help probes and command evidence without running project operations."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from Scripts.cli_rollout import Rollout, check_checkout
from Scripts.documentation_history import local_git_environment, main_tip, merge_base
from Scripts.help_baseline import Comparison, compare_checkout
from Scripts.help_expectations import root_expectations
from Scripts.help_probe import observe
from Scripts.source_inventory import tracked_paths


def identity(root: Path) -> tuple[str, str]:
    """Distinguish the local commit from indexed paths and actual working file contents."""
    revision = (
        subprocess.check_output(
            ["git", "--no-replace-objects", "rev-parse", "--verify", "HEAD"], cwd=root, env=local_git_environment()
        )
        .decode()
        .strip()
    )
    digest = sha256()
    paths = tracked_paths(root)
    if "Makefile" not in paths or "Scripts/check_help.py" not in paths:
        raise ValueError("missing tracked help inputs")
    for path in paths:
        digest.update(path.encode() + b"\0")
        digest.update(sha256((root / path).read_bytes()).digest())
    return revision, digest.hexdigest()


def report(comparison: Comparison, rollout: Rollout, *, final: bool) -> dict[str, object]:
    """Show pending and excluded sources independently from verified per-command counts."""
    failures = []
    for result in (comparison, rollout):
        try:
            result.require_valid(final=final)
        except ValueError as error:
            failures.extend(str(error).splitlines())
    entries = [asdict(item) for item in rollout.entries]
    totals = None
    if rollout.entries and not rollout.pending and not rollout.problems:
        totals = {
            "actions": sum(item.actions for item in rollout.entries),
            "spellings": sum(item.spellings for item in rollout.entries),
        }
    return {
        "base": comparison.base,
        "policy": "final" if final else "rollout",
        "failures": failures,
        "make": json.loads(comparison.matrix.report()),
        "pending_pages": comparison.pending,
        "cli": {
            "entries": entries,
            "totals": totals,
            "pending": rollout.pending,
            "excluded": [item._asdict() for item in rollout.excluded],
        },
    }


def check(root: Path, base: str, *, final: bool) -> dict[str, object]:
    """Probe one stable trusted checkout and compare both inventories against local history.

    Keep the working tree and index unchanged during collection. Reject
    different endpoints. This check cannot detect edits reversed mid-run.
    Platform coverage for other hosts requires their own CI runs.
    """
    revision, digest = identity(root)
    common = merge_base(root, base, revision)
    source = (root / "Makefile").read_bytes()
    observed = observe(source, root_expectations(source), revision, sys.platform)
    comparison = compare_checkout(root, base, revision, {sys.platform}, observed)
    rollout = check_checkout(root, base)
    if comparison.base != common or identity(root) != (revision, digest):
        raise ValueError("checkout or history changed during verification")
    result = report(comparison, rollout, final=final)
    result.update(revision=revision, checkout_sha256=digest, requested_base=base)
    return result


def run(base: str | None, *, final: bool) -> int:
    """Write one JSON document or fail closed on invalid inputs without fetching history."""
    root = Path(__file__).resolve().parents[1]
    try:
        result = check(root, main_tip(root) if base is None else base, final=final)
    except (OSError, ValueError, SyntaxError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(json.dumps({"error": str(error)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(bool(result["failures"]))
