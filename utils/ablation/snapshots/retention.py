"""Plan retention within a locked publication graph without modifying reports."""

from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .inventory import Generation

ACTIONS = ("cleanup", "cleanup-dry-run", "pin", "unpin")
POLICIES = ("disabled", "latest", "count", "age", "size", "hybrid", "manual")


@dataclass(frozen=True)
class Retention:
    """Keep safety invariants independent of policy limits."""

    enabled: bool = True
    policy: str = "count"
    keep_last: int = 3
    minimum_valid_snapshots: int = 2
    max_age_days: float | None = None
    max_size_mb: float | None = None
    automatic_cleanup: bool = True
    cleanup_after_success: bool = True
    protect_pinned_snapshots: bool = True
    protect_referenced_snapshots: bool = True
    remove_orphaned_snapshots: bool = False
    migration_policy: str = "preserve_existing"

    def __post_init__(self) -> None:
        for count in (self.keep_last, self.minimum_valid_snapshots):
            if type(count) is not int or count < 1:
                raise ValueError("Expected positive retention counts")
        for value in (self.max_age_days, self.max_size_mb):
            if value is not None and (
                type(value) not in (int, float) or not 0 < value <= 2**63 or not math.isfinite(value)
            ):
                raise ValueError("Expected finite positive retention limits")
        if self.policy not in POLICIES:
            raise ValueError("Unknown retention policy")
        if self.policy == "age" and self.max_age_days is None:
            raise ValueError("Age retention requires max_age_days")
        if self.policy == "size" and self.max_size_mb is None:
            raise ValueError("Size retention requires max_size_mb")
        if (
            not self.protect_pinned_snapshots
            or not self.protect_referenced_snapshots
            or self.remove_orphaned_snapshots
            or self.migration_policy != "preserve_existing"
        ):
            raise ValueError("Snapshot protection cannot be disabled")

    def automatic(self) -> bool:
        """Run only when explicitly enabled for successful publications."""
        return (
            self.enabled
            and self.automatic_cleanup
            and self.cleanup_after_success
            and self.policy not in ("disabled", "manual")
        )


def arguments(parser: ArgumentParser) -> None:
    """Expose maintenance controls without altering the scientific configuration."""
    parser.add_argument("--snapshot-id")
    parser.add_argument("--retention-policy", dest="policy", choices=POLICIES)
    parser.add_argument("--keep-last", type=int)
    parser.add_argument("--minimum-valid-snapshots", type=int)
    parser.add_argument("--max-age-days", type=float)
    parser.add_argument("--max-size-mb", type=float)
    parser.add_argument("--no-auto-cleanup", dest="automatic_cleanup", action="store_false")


def configure(values: dict[str, Any], args: dict[str, Any]) -> Retention:
    """Apply CLI overrides and validate snapshot identifiers."""
    for key in values.keys() & args.keys():
        values[key] = args.pop(key)
    snapshot = args.get("snapshot_id")
    if args.get("mode") in ("pin", "unpin"):
        if not snapshot or not re.fullmatch("[a-f0-9]{32}", snapshot):
            raise ValueError("Pin and unpin require a valid --snapshot-id")
    elif snapshot is not None:
        raise ValueError("--snapshot-id requires pin or unpin")
    return Retention(**values)


@dataclass(frozen=True)
class Registration:
    """Bind each new generation to its location, checksum and publication scope."""

    digest: str
    created: float
    roots: tuple[str, ...]
    owner: str
    pinned: bool = False
    directory: str | None = None

    def path(self, root: Path, version: str) -> Path:
        """Recover the registered source without inferring placement from current.json."""
        return root / self.directory if self.directory is not None else root / "snapshots" / version


@dataclass
class Decision:
    """Explain why an individual generation may or may not be removed."""

    snapshot_id: str
    size_bytes: int
    created_at: float | None
    age_days: float | None
    pinned: bool
    retention_status: str = "retained"
    retention_reason: str = "within limits"
    unmet_bytes: int = 0

    def record(self) -> dict[str, Any]:
        """Return machine-readable fields for CSV and JSON reports."""
        return asdict(self)


def plan(
    rows: list[Generation], registrations: dict[str, Registration], pins: set[str], policy: Retention, now: float
) -> dict[str, Decision]:
    """Plan combined removals before considering their individual dependencies."""
    if any(row.errors for row in rows) or len({row.version for row in rows}) != len(rows):
        raise ValueError("Unverified inventory prevents cleanup")
    roots = {str(row.root.resolve()) for row in rows}
    decisions = {}
    for row in rows:
        entry = registrations.get(row.version)
        created = entry.created if entry else None
        age = (now - created) / 86400 if created is not None else None
        decision = Decision(
            row.version, row.size_bytes, created, age, row.version in pins or bool(entry and entry.pinned)
        )
        decisions[row.version] = decision
        reason = ""
        if row.current:
            reason = "current"
        elif decision.pinned:
            reason = "pinned"
        elif not entry:
            reason = "unmanaged history"
        elif entry.digest != row.digest or age is None or age < 0:
            reason = "unverified registration"
        elif not set(entry.roots) <= roots:
            reason = "external publication scope"
        if reason:
            decision.retention_status, decision.retention_reason = "protected", reason

    groups: dict[Path, list[Generation]] = {}
    for row in rows:
        groups.setdefault(row.root, []).append(row)
    protected: set[str] = set()
    # v1 combined manifests can reference individual generations only.
    for group in sorted(groups.values(), key=lambda items: not any(row.references for row in items)):
        ordered = sorted(group, key=lambda row: (row.current, decisions[row.version].created_at or 0, row.version))
        remaining = sum(row.size_bytes for row in group)
        maximum = policy.keep_last if policy.policy != "latest" else 1
        limit = policy.max_size_mb if policy.policy in ("size", "hybrid") else None
        budget = int(limit * 1024**2) if limit is not None else None
        for index, row in enumerate(ordered):
            count = len(ordered) - index
            decision = decisions[row.version]
            cause = ""
            if policy.policy in ("count", "hybrid", "latest", "manual") and count > maximum:
                cause = "count"
            if (
                policy.policy in ("age", "hybrid")
                and policy.max_age_days
                and (decision.age_days or 0) > policy.max_age_days
            ):
                cause = "age"
            if budget is not None and remaining > budget:
                cause = "size"
            if decision.retention_status != "protected":
                if row.version in protected:
                    decision.retention_status, decision.retention_reason = "protected", "retained reference"
                elif count <= policy.minimum_valid_snapshots:
                    decision.retention_status, decision.retention_reason = "protected", "recovery floor"
                elif cause and policy.enabled and policy.policy != "disabled":
                    decision.retention_status, decision.retention_reason = "eligible", cause
                    remaining -= row.size_bytes
            if decision.retention_status != "eligible":
                protected.update(version for _, version, _ in row.references)
        if budget is not None:
            for row in group:
                decisions[row.version].unmet_bytes = max(0, remaining - budget)
    return decisions
