"""Shared nonrecursive file discovery with caller-owned filtering and diagnostics."""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


def discover_files(directory: str, extension: str, match_names: set | None,
                   ignored: Callable[[str, str], bool], on_ignore: Callable[[str], Any],
                   on_skip: Callable[[str], Any], *, filesystem: Any = os) -> list[str]:
    """Return sorted paths; retain ignore-before-isfile and extension matching order."""
    files = []
    for item in filesystem.listdir(directory):
        item_path = filesystem.path.join(directory, item)
        filename = filesystem.path.basename(item_path)
        if ignored(filename, item_path):
            on_ignore(filename)
            continue
        if filesystem.path.isfile(item_path) and item.lower().endswith(extension):
            if match_names is not None and filename not in match_names:
                on_skip(filename)
                continue
            files.append(item_path)
    return sorted(files)
