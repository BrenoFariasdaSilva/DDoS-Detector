"""Detect rollout drift without crediting unresolved command sources as documented."""

from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

from Scripts.cli_action_coverage import Coverage, verify_actions
from Scripts.cli_discovery import discover
from Scripts.cli_publication_flags import publication_actions
from Scripts.documentation_history import merge_base
from Scripts.help_documentation import documentation_check, reviewed_section
from Scripts.help_pages import Arguments
from Scripts.python_declarations import revision_sources
from Scripts.source_inventory import tracked_paths

REGISTRY = "Scripts/cli_reviews.json"


class Review(NamedTuple):
    """Associate one pinned source with consuming commands and any incomplete review."""

    entries: tuple[str, ...]
    pending: str


class Verified(NamedTuple):
    """Bind an independently verified entry to all its consuming source paths."""

    coverage: Coverage
    paths: frozenset[str]


class Rollout(NamedTuple):
    """Keep verified per-entry counts separate from unknown repository-wide totals."""

    entries: tuple[Coverage, ...]
    pending: tuple[str, ...]
    problems: tuple[str, ...]

    def require_valid(self, *, final: bool) -> None:
        """Block drift immediately and unresolved totals at final integration."""
        if self.problems:
            raise ValueError("\n".join(self.problems))
        if final and (self.pending or not self.entries):
            raise ValueError("unknown argument denominator")


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous source records before decoding review decisions."""
    if len(items) != len(dict(items)):
        raise ValueError("duplicate review field")
    return dict(items)


def _reviews(files: Mapping[str, bytes]) -> dict[str, Review]:
    """Read source-bound decisions, rejecting stale bytes and unsupported records."""
    rows = json.loads(files.get(REGISTRY, b"[]"), object_pairs_hook=_unique)
    if not isinstance(rows, list):
        raise ValueError("invalid review list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "sha256", "entries", "pending"}:
            raise ValueError("invalid review fields")
        path, entries, pending = row["path"], row["entries"], row["pending"]
        if not isinstance(path, str) or path not in files or path in result:
            raise ValueError("unknown or duplicate reviewed source")
        if sha256(files[path]).hexdigest() != row["sha256"]:
            raise ValueError(f"stale source review {path}")
        if (
            not isinstance(entries, list)
            or any(not isinstance(name, str) or not name.strip() for name in entries)
            or len(entries) != len(set(entries))
            or not isinstance(pending, str)
            or not (entries or pending.strip())
        ):
            raise ValueError(f"invalid source decision {path}")
        result[path] = Review(tuple(entries), pending.strip())
    return result


def _sites(files: Mapping[str, bytes]) -> dict[str, list[tuple[str, bytes]]]:
    """Retain ordered call text, dynamic sites and manual script inputs by path."""
    python = {path: data for path, data in files.items() if path.endswith(".py")}
    found: dict[str, list[tuple[str, bytes]]] = {}
    for site in discover(python):
        lines = python[site.path].split(b"\n")[site.line - 1 : site.end_line]
        lines[-1] = lines[-1][: site.end_column]
        lines[0] = lines[0][site.column :]
        found.setdefault(site.path, []).append((site.kind, b"\n".join(lines)))
    for path, source in files.items():
        if path.endswith((".sh", ".ps1")) or (path.endswith((".js", ".mjs", ".cjs")) and b"process.argv" in source):
            found[path] = [("manual", source)]
    return found


def compare_sources(
    base: Mapping[str, bytes], current: Mapping[str, bytes], verified: Mapping[str, Verified]
) -> Rollout:
    """Compare independent snapshots with fresh, individually verified command results.

    Include non-test Python, shell and JavaScript sources and the review
    registry in both mappings. Require explicit source review even when
    a changed helper leaves registration text untouched. Pending-only
    decisions cannot authorize new sites. Never infer completeness from
    equal counts or automatically renew a pin.
    """
    old, new = _sites(base), _sites(current)
    prior, reviews = _reviews(base), _reviews(current)
    problems = []
    pending = []
    for path in sorted(old.keys() | new.keys() | prior.keys() | reviews.keys()):
        previous = prior.get(path, Review((), ""))
        review = reviews.get(path)
        if path in old and path not in new:
            problems.append(f"removed CLI source {path}")
        if path in prior and (not review or not set(previous.entries) <= set(review.entries)):
            problems.append(f"lost review {path}")
        if not review:
            pending.append(f"{path} unclassified")
            if base.get(path) != current.get(path):
                problems.append(f"unreviewed change {path}")
        else:
            if review.pending:
                pending.append(f"{path} {review.pending}")
            if not review.entries and old.get(path) != new.get(path):
                problems.append(f"changed CLI sites need entry evidence {path}")
    expected = {name for review in reviews.values() for name in review.entries}
    for name in sorted(expected | verified.keys()):
        result = verified.get(name)
        paths = {path for path, review in reviews.items() if name in review.entries}
        if not paths or not result or result.paths != paths or result.coverage.entry != name or result.coverage.problem:
            problems.append(f"unverified command {name}")
    return Rollout(tuple(verified[name].coverage for name in sorted(verified)), tuple(pending), tuple(problems))


def _tracked(path: str) -> bool:
    """Retain command candidates and review data independently of parser ownership."""
    return not path.startswith("tests/") and (
        path == REGISTRY or path.endswith((".py", ".sh", ".ps1", ".js", ".mjs", ".cjs"))
    )


def check_checkout(root: Path, base: str) -> Rollout:
    """Compare tracked edits with the verified merge base and exercise the real pilot.

    Run from the same development checkout as the imported factories.
    Inspect dynamic publication declarations as a drift control only.
    Their full public command remains pending. Supply additional verified
    families here as they acquire independent ownership and content pins.
    """
    common = merge_base(root, base)
    _, blobs = revision_sources(root, common, all_files=True)
    previous = {path: data for path, data in blobs.items() if _tracked(path)}
    current = {path: (root / path).read_bytes() for path in tracked_paths(root) if _tracked(path)}
    publication_actions(current["Scripts/zenodo_publish.py"])
    arguments = documentation_check().arguments
    if not isinstance(arguments, Arguments):
        raise ValueError("missing documentation parser")
    section, approved = reviewed_section((root / "Makefile").read_text(encoding="utf-8"))
    check = "check-docstrings"
    verified = Verified(
        verify_actions(check, arguments, section, approved),
        frozenset({"Scripts/check_docstrings.py", "Scripts/documentation_report.py"}),
    )
    return compare_sources(previous, current, {check: verified})
