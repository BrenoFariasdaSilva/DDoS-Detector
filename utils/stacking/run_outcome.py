"""Track unresolved work only for the lifetime of a selected-run execution."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


class PartialExit(SystemExit):
    """An orderly incomplete execution, distinct from an OOM or training error."""

    def __init__(self):
        """Return status three for remaining selected work."""
        super().__init__(3)


class Outcomes:
    """Revisiting the same dataset/run replaces its earlier observation."""

    def __init__(self) -> None:
        """Start an empty invocation ledger."""
        self.partitions: dict[tuple, dict] = {}
        self.observed_pending = 0

    def record(self, partition: tuple, counts: dict) -> None:
        """Replace the latest reconciled counts for this partition."""
        # A repeated dataset still needs its own incomplete phase message.
        self.observed_pending += counts["pending"]
        self.partitions[partition] = counts

    def counts(self) -> dict:
        """Sum each final observation once, including limiting reasons."""
        totals: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        for row in self.partitions.values():
            totals.update({k: v for k, v in row.items() if k != "reasons"})
            reasons.update(row["reasons"])
        return dict(totals, reasons=dict(reasons))

    def describe(self) -> str:
        """Summarize verified and pending work for the operator."""
        counts = self.counts()
        return (
            f"Incomplete Stacking execution | Eligible: {counts['eligible']} | Verified: {counts['verified']}"
            f" | Committed: {counts['committed']} | Recovered: {counts['recovered']}"
            f" | Pending: {counts['pending']} | Resource deferred: {counts['deferred']}"
            f" | Unsupported: {counts['unsupported']} | Reasons: {counts['reasons']}"
            " | Retry with the same scientific arguments after resolving capacity or measurement limits."
        )


_current: ContextVar[Outcomes | None] = ContextVar("stacking_outcomes", default=None)


def current_outcomes() -> Outcomes:
    """Require an active selected-run invocation."""
    value = _current.get()
    if value is None:
        raise RuntimeError("Missing selected-run outcome scope")
    return value


@contextmanager
def outcomes():
    """Install a fresh ledger and restore the enclosing execution on exit."""
    total = Outcomes()
    token = _current.set(total)
    try:
        yield total
    finally:
        _current.reset(token)


def batch(function):
    """Direct API callers still receive AdmissionError after all runnable work."""

    @wraps(function)
    def run(*args, **kwargs):
        if _current.get() is not None:
            return function(*args, **kwargs)
        with outcomes() as total:
            result = function(*args, **kwargs)
            if total.counts().get("pending"):
                from utils.stacking.run_budget import AdmissionError

                raise AdmissionError(total.describe())
            return result

    return run
