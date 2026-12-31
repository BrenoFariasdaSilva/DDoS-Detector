"""Validate redirected help evidence against the checked-out merge and expected CI host."""

import json
import os
from pathlib import Path
import sys

from Scripts.cli_rollout import check_checkout
from Scripts.help_baseline import compare_checkout
from Scripts.help_evidence import Observation, Outcome, Route
from Scripts.help_verification import identity, report


def validate(text: str, root: Path, head: str, base: str, platform: str, policy: str) -> dict[str, object]:
    """Reconstruct the canonical report from observed routes and fresh checkout inventories.

    Accept only the exact JSON line emitted by the checker on this runner.
    Reject missing or extra records, stale revisions and mismatched counts.
    The guarded probe owns execution. This reader checks the consistency
    of its observations without executing Make a second time.
    """
    if policy not in {"rollout", "final"} or not platform or platform != sys.platform:
        raise ValueError("unexpected CI policy or host")
    revision, digest = identity(root)
    if head != revision:
        raise ValueError("unexpected CI revision")
    rows = []
    try:
        for row in json.loads(text)["make"]["observations"]:
            rows.append(
                Observation(
                    row["revision"],
                    row["platform"],
                    Route(**row["route"]),
                    Outcome(row["outcome"]),
                    row["reason"],
                )
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid help observations") from error
    comparison = compare_checkout(root, base, revision, {platform}, rows)
    if comparison.base != base:
        raise ValueError("expected a proposed merge containing the base commit")
    commands = check_checkout(root, base)
    expected = report(comparison, commands, final=policy == "final")
    expected.update(revision=revision, checkout_sha256=digest, requested_base=base)
    if text != json.dumps(expected, sort_keys=True) + "\n":
        raise ValueError("inconsistent help report")
    return expected


def enforce() -> None:
    """Print verified evidence and exit nonzero for invalid input or a failed policy."""
    result = validate(
        sys.stdin.read(),
        Path.cwd(),
        os.environ["GITHUB_SHA"],
        os.environ["BASE"],
        os.environ["HOST_PLATFORM"],
        os.environ["POLICY"],
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["failures"]:
        raise SystemExit(1)
