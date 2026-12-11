"""Translate structured HPO progress to bounded Telegram notifications."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from utils.hpo_progress import SearchProgress


@dataclass(frozen=True)
class TelegramSettings:
    """Shared Telegram settings, including defaults for dataset-local YAML."""

    enabled: bool = True
    verify_env: bool = True
    progress_pct: int = 10

    @classmethod
    def from_config(cls, config: Mapping) -> "TelegramSettings":
        """Resolve shared settings without modifying experiment configuration."""
        section = config.get("telegram", {})
        if not isinstance(section, Mapping):
            raise ValueError("telegram must be a mapping")
        enabled = section.get("enabled", True)
        verify_env = section.get("verify_env", True)
        pct = section.get("progress_pct", 10)
        if not isinstance(enabled, bool) or not isinstance(verify_env, bool):
            raise ValueError("telegram.enabled and telegram.verify_env must be booleans")
        if type(pct) is not int or not 0 <= pct <= 100:
            raise ValueError("telegram.progress_pct must be an integer from 0 to 100")
        return cls(enabled, verify_env, pct)


def notify(send: Callable[[str], object], message: str) -> bool:
    """Report durable acceptance while isolating failures and preserving interruption.

    Legacy callbacks returning None are accepted for compatibility. Production
    senders return an explicit boolean after the local outbox commit.
    """
    try:
        if send(message) is False:
            logging.getLogger(__name__).warning("HPO Telegram notification not accepted")
            return False
        return True
    except Exception:
        logging.getLogger(__name__).warning("HPO Telegram notification failed")
        return False


class SearchNotifier:
    """Report recovery, newly crossed milestones and final model publication."""

    def __init__(self, send: Callable[[str], object], context: str, progress_pct: int):
        self._send = send
        self._context = context
        self._interval = progress_pct
        self._last_block = 0
        self._queued_block = 0
        self._pending: list[tuple[str, int]] = []

    def __call__(self, event: SearchProgress) -> None:
        percent = event.completed * 100 // event.total
        block = percent // self._interval if self._interval else 0
        counts = f"{event.completed}/{event.total} trials ({percent}%)"
        if event.phase == "recovered":
            self._queued_block = block
            message = f"Search started | Recovered {counts} | Pending {event.total - event.completed}"
        elif event.phase == "durable":
            if not self._interval or block <= self._queued_block:
                self._flush()
                return
            self._queued_block = block
            message = f"Search progress | Saved {counts} | Elapsed {event.elapsed:.0f}s"
        elif event.phase == "refit":
            message = f"All trials saved ({event.total}); fitting and exporting winning model"
        else:
            message = f"All trials saved ({event.total}); reusing verified model export"
        self._pending.append((f"HPO | {self._context} | {message}", block))
        self._flush()

    def _flush(self) -> None:
        """Retry the original unaccepted payload before later eligible events."""
        while self._pending:
            message, block = self._pending[0]
            if not notify(self._send, message):
                return
            self._last_block = max(self._last_block, block)
            self._pending.pop(0)
