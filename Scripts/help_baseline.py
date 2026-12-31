"""Compare checkout help with the unique Git merge base without running historical code."""

from collections.abc import Iterable, Mapping
from pathlib import Path
import re
import subprocess
from typing import NamedTuple

from Scripts.documentation_history import local_git_environment, merge_base
from Scripts.help_dispatch import generated_region, verify_dispatch
from Scripts.help_evidence import Matrix, Observation, Outcome, Rule, reconcile_routes
from Scripts.make_rules import REVIEWER, make_input, repository_rules, reviewer_template
from Scripts.python_declarations import revision_sources
from Scripts.source_inventory import tracked_paths


class Inventory(NamedTuple):
    """Keep discovered commands and generated page identities separate by entry point."""

    rules: set[Rule]
    pages: set[Rule]


class Comparison(NamedTuple):
    """Report historical identity, verified evidence, outstanding pages and rollout blockers."""

    base: str
    matrix: Matrix
    pending: tuple[Rule, ...]
    regressions: tuple[str, ...]

    def require_valid(self, *, final: bool) -> None:
        """Allow known pending pages during rollout only and demand all routes at completion."""
        if self.regressions:
            raise ValueError("\n".join(self.regressions))
        if final:
            self.matrix.require_complete()
            if self.pending:
                raise ValueError("incomplete operation pages")


_PAGE = re.compile(r"^override define HELP_PAGE_(\S+)$", re.MULTILINE)


def inventory(files: Mapping[str, str]) -> Inventory:
    """Read page identities without using the live registry to interpret earlier commits.

    Historical generated definitions establish a minimum obligation only.
    Current rendered bytes and route observations are checked separately.
    """
    rules = repository_rules(files)
    sources = dict(files)
    sources[REVIEWER] = reviewer_template(files["utils/reviewer.py"])
    pages: set[Rule] = set()
    for path, text in sources.items():
        if path == "utils/reviewer.py":
            continue
        for goal in _PAGE.findall(text):
            key = path, goal
            if key in pages or key not in rules:
                raise ValueError(f"duplicate or stale help page {path} {goal}")
            pages.add(key)
    return Inventory(rules, pages)


def compare(
    base: str,
    before: Inventory,
    after: Inventory,
    platforms: set[str],
    revision: str,
    observations: Iterable[Observation],
) -> Comparison:
    """Check stable target and route identities against independently verified inputs.

    Reject removals until an explicit migration is reviewed. Require safe
    root routing even on legacy targets. Only existing reviewer commands
    without pages can remain untested during rollout. Never infer platform
    support from the subset of successful jobs.
    """
    if not before.rules or not before.pages <= before.rules or not after.pages <= after.rules:
        raise ValueError("invalid help baseline")
    matrix = reconcile_routes(after.rules, platforms, revision, observations)
    problems = []
    for path, target in sorted(before.rules - after.rules):
        problems.append(f"removed command {path} {target}")
    required = before.pages | (after.rules - before.rules)
    for path, target in sorted(required - after.pages):
        problems.append(f"missing required page {path} {target}")
    for row in matrix.rows:
        path, target, form = row.route
        key = path, target or "help"
        pending_reviewer = path == REVIEWER and (
            (not target and not any(name == REVIEWER for name, _ in after.pages))
            or (key in before.rules and key not in after.pages)
        )
        if (
            row.outcome is Outcome.FAILED
            or (row.outcome is Outcome.UNTESTED and not pending_reviewer)
            or (key in after.pages and row.outcome is not Outcome.VERIFIED)
        ):
            problems.append(f"{row.platform} {path} {target} {form}: {row.reason}")
    return Comparison(base, matrix, tuple(sorted(after.rules - after.pages)), tuple(problems))


def compare_checkout(
    root: Path, base: str, revision: str, platforms: set[str], observations: Iterable[Observation]
) -> Comparison:
    """Resolve history locally and validate tracked edits against the checked dispatcher.

    The supplied revision must be HEAD. Collect observations from the same
    checkout without concurrent edits. Missing or ambiguous history fails
    before any comparison. No historical source is executed.
    """
    head = subprocess.check_output(
        ["git", "--no-replace-objects", "rev-parse", "--verify", "HEAD"], cwd=root, env=local_git_environment()
    )
    if head.decode().strip() != revision:
        raise ValueError("invalid checkout revision")
    common = merge_base(root, base)
    _, blobs = revision_sources(root, common, all_files=True)
    prior = inventory({name: data.decode() for name, data in blobs.items() if make_input(name)})
    current = {name: (root / name).read_bytes() for name in tracked_paths(root) if make_input(name)}
    verify_dispatch(current["Makefile"])
    candidate = inventory({name: data.decode() for name, data in current.items()})
    registered = {("Makefile", goal) for goal in _PAGE.findall(generated_region().decode())}
    if {key for key in candidate.pages if key[0] == "Makefile"} != registered:
        raise ValueError("unregistered root page")
    return compare(common, prior, candidate, platforms, revision, observations)
