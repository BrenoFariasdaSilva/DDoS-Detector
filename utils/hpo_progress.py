"""Typed, best-effort progress events for the active HPO search."""

from utils.oom_artifact import record_validated_recovery

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SearchProgress:
    """Coordinator-owned snapshot of validated, durably stored trials."""

    phase: Literal["recovered", "durable", "refit", "reuse"]
    completed: int
    total: int
    elapsed: float


ProgressCallback = Callable[[SearchProgress], None]


def emit_progress(callback: ProgressCallback | None, event: SearchProgress) -> None:
    """Do not let an optional observer change search success or persistence."""
    if event.completed > 0 and event.phase in {"recovered", "reuse"}:
        record_validated_recovery(
            "HPO validated trial/model cache", f"{event.completed}/{event.total} trials; {event.phase}"
        )
    if callback is None:
        return
    try:
        callback(event)
    except Exception:
        logging.getLogger(__name__).warning("HPO progress observer failed", exc_info=True)
