"""Typed, best-effort progress events for the active HPO search."""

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
    if callback is None:
        return
    try:
        callback(event)
    except Exception:
        logging.getLogger(__name__).warning("HPO progress observer failed", exc_info=True)
