"""Shared stream redirection and verbose-message selection.

Logger ownership, creation options and background monitor lifecycle remain
with entry points. No logging or Telegram side effects occur on import.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


def emit_verbose(verbose: Any, true_string: Any, false_string: Any, output: Callable[..., Any], *,
                 truthy_messages: bool = False) -> None:
    """Emit the selected message, preserving the legacy RFE truthiness policy."""
    if truthy_messages:
        if verbose:
            if true_string:
                output(true_string)
        elif false_string:
            output(false_string)
    elif verbose and true_string != "":
        output(true_string)
    elif false_string != "":
        output(false_string)


def redirect_streams(logger: Any, streams: Any) -> None:
    """Attach an already-created logger to both streams in historical order."""
    streams.stdout = logger
    streams.stderr = logger


def prepare_log_path(logs_dir: str | Path, stem: str, filesystem: Any = os) -> Path:
    """Create the log directory and resolve the selected script/run filename."""
    filesystem.makedirs(logs_dir, exist_ok=True)
    return Path(logs_dir) / f"{stem}.log"
