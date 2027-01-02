"""Publish deterministic offline file header checks for explicit committed comparisons.

================================================================================
Committed Header Report (header_report.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Reports repository and change coverage without loading candidate code.

Core capabilities:
    - Counts inline and mapped declarations separately from supported credits.
    - Enforces physical and indirect changes during rollout or all files in strict mode.

Usage:
    - Import check from a trusted checkout and pass the root and two full commit IDs.
    - Print check.__doc__ for executable examples, policy and exit codes.

Outputs:
    - Writes one JSON line to standard output and returns a process status.

Notes & conventions:
    - The report checks recorded evidence. Independent review must verify accuracy.

Execution Modes:
    - Default rollout and optional strict checks use complete local history.

TODOs:
    - Workflow integration belongs to the caller.

Dependencies:
    - Requires Python, Git and repository header inventory and evidence readers.
"""

from collections import Counter
from collections.abc import Set
from hashlib import sha256
import json
from pathlib import Path
import unicodedata
import warnings

from Scripts import header_credits
from Scripts.header_coverage import Result, coverage
from Scripts.header_inventory import Inventory, inventory
from Scripts.header_origins import origins

_EXTERNAL = {
    "LICENSE",
    "examples/wine/wine.data",
    ".assets/Images/Github.svg",
    ".assets/Sounds/NotificationSound.wav",
}


def _imports(comparison: Inventory, extra: Set[str]) -> set[str]:
    """Require review of known or suspected imports, inherited records and exact content transfers."""
    before, after = comparison.base.entries, comparison.candidate.entries
    if not extra <= (before.keys() | after.keys()):
        raise ValueError("untracked import selection")
    paths = _EXTERNAL.union(extra)
    for tree in (before, after):
        for path, blob in tree.items():
            if path.startswith(".assets/Icons/") and path.lower().endswith((".svg", ".png")):
                paths.add(path)
            if path.startswith("docs/header-credits/"):
                for record in header_credits._records(path, blob.data):
                    if record.reason == "imported":
                        paths.add(record.path)
    objects = {tree[p].oid for tree in (before, after) for p in paths if p in tree}
    return {p for p, blob in after.items() if p in paths or blob.oid in objects}


def _counts(rows: list[Result]) -> dict[str, object]:
    """Count structural categories and mechanically covered paths once within one scope."""
    return {
        "total": len(rows),
        "structure": Counter(row.structure for row in rows),
        "provenance": Counter(row.provenance for row in rows),
        "inline": sum(row.structure == "inline" for row in rows),
        "mapped": sum(row.structure == "mapped" for row in rows),
        "covered": sum(row.covered for row in rows),
        "credit_matches": sum(row.provenance == "evidence" for row in rows),
        "covered_inline": sum(row.covered and row.structure == "inline" for row in rows),
        "covered_mapped": sum(row.covered and row.structure == "mapped" for row in rows),
        "unresolved": sum(row.structure in {"inline", "mapped"} and not row.covered for row in rows),
    }


def _location(path: str) -> str:
    """Replace potentially sensitive or control-bearing Git names with stable path fingerprints."""
    if not path.isprintable() or set("@%&#").intersection(unicodedata.normalize("NFKC", path)):
        return "sha256:" + sha256(path.encode()).hexdigest()
    return path


def _report(comparison: Inventory, rows: dict[str, Result], strict: bool) -> tuple[dict[str, object], int]:
    """Produce full and overlapping change totals plus one safe location for every unresolved path."""
    full = list(rows.values())
    affected = [row for row in full if row.changed or row.indirect]
    report: dict[str, object] = {
        "merge_base": comparison.base.revision,
        "revision": comparison.candidate.revision,
        "strict": strict,
        "full": _counts(full),
        "changed": _counts([row for row in full if row.changed]),
        "indirect": _counts([row for row in full if row.indirect]),
        "affected": _counts(affected),
        "deletions": sum(change.kind == "deleted" for change in comparison.changes),
        "gaps": [{"path": _location(path), **row._asdict()} for path, row in sorted(rows.items()) if not row.covered],
    }
    return report, int(any(not row.covered for row in (full if strict else affected)))


def check(root: Path, base: str, revision: str, *, strict: bool = False, imported: Set[str] = frozenset()) -> int:
    """Print one deterministic JSON line for two full local Git commit IDs and return the exit code.

    Run from a trusted checkout with BASE and HEAD_SHA set to full SHA-1 commit
    IDs in the environment. Use the repository root as a Path, including spaces.
    Print help without opening a repository or traversing history.

        python -B -c 'from Scripts.header_report import check; print(check.__doc__)'

    Compare the candidate with its unique merge base in default rollout mode.

        python -B -c 'import os; from pathlib import Path; from Scripts.header_report import check; raise SystemExit(
            check(Path.cwd(), os.environ["BASE"], os.environ["HEAD_SHA"]))'

    Pass strict=True to enforce all candidate files. The default False enforces
    added, copied, edited and renamed paths plus indirect changes to mapping
    and credit records. Affected counts their union. Deleted files do not count
    toward the candidate total. Supply imported as additional literal paths
    in either snapshot, default empty. Known and previously cited imports remain
    subject to evidence checks. Validate new imported material independently.

    Exit 0 means enforced coverage is complete, 1 means gaps remain, 2 indicates
    unavailable or unsafe Git history or inventory, and 3 indicates invalid
    evidence or policy inputs. Offsets count bytes from zero. Sensitive paths
    use SHA-256 of the UTF-8 name. Review factual accuracy separately.
    """
    failure = "evidence"
    try:
        if type(strict) is not bool or not isinstance(imported, Set):
            raise ValueError("invalid report policy")
        failure = "history"
        if not isinstance(root, Path) or not isinstance(base, str) or not isinstance(revision, str):
            raise ValueError("invalid root or revision")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            comparison = inventory(root, base, revision)
            evidence = origins(root, comparison.candidate)
            failure = "evidence"
            rows = coverage(comparison, evidence, _imports(comparison, imported))
            report, code = _report(comparison, rows, strict)
            report["base"] = base.lower()
    except (OSError, ValueError, TypeError, LookupError, OverflowError, RecursionError, Warning):
        report, code = {"error": failure}, 2 if failure == "history" else 3
    report["exit_code"] = code
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return code
