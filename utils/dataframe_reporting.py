"""Shared DataFrame styling and table export mechanics.

Rendering and CSV persistence policies stay with entry points. No browser or
pandas Styler import is performed by this module at import time.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from utils.atomic_file import atomic_write


def column_stripes(row: Any) -> list[str]:
    """Alternate columns, preserving the legacy stacking/main CSS strings."""
    return ["background-color: #ffffff" if i % 2 == 0 else "background-color: #f2f2f2" for i in range(len(row))]


def row_stripes(row: Any) -> list[str]:
    """Alternate rows using the existing numeric-index convention."""
    background = "white" if row.name % 2 == 0 else "#f2f2f2"
    return [f"background-color: {background};" for _ in row.index]


def style_frame(frame: Any, stripe: Callable[..., Any], *, bordered: bool = False) -> Any:
    """Apply caller-selected stripes and, optionally, existing border CSS."""
    styled = frame.style.apply(stripe, axis=1)
    if bordered:
        styled = styled.set_table_attributes('style="border-collapse:collapse; width:100%;"')
        styled = styled.set_properties(border="1px solid #ddd", padding="6px")
    return styled


def prepare_output_path(
    path: str | Path, *, check_writable: bool = False, always_mkdir: bool = False, filesystem: Any = os
) -> Path:
    """Create an output directory under the caller's existing write-check policy."""
    output = Path(path)
    parent = output.parent
    if always_mkdir or not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    if check_writable and not filesystem.access(str(parent), filesystem.W_OK):
        raise PermissionError(f"Directory not writable: {parent}")
    return output


def render_frame(
    frame: Any,
    output: str | Path,
    styler: Callable[..., Any],
    exporter: Callable[..., Any],
    *,
    beside_csv: bool = False,
    filesystem: Any = os,
) -> str | None:
    """Render via caller callbacks, retaining string/path and return conventions."""
    if beside_csv:
        png_path = str(Path(output).with_suffix(".png"))
        exporter(styler(frame), png_path)
        return png_path
    path = prepare_output_path(output, check_writable=True, filesystem=filesystem)
    exporter(styler(frame), path)
    return None


def maybe_render(frame: Any, visualizable: Any, render: Callable[[], Any], warn: Callable[[Exception], Any]) -> None:
    """Render only small tables; leave an already-written CSV intact on failure."""
    if visualizable and len(frame) <= 100:
        try:
            render()
        except Exception as error:
            from utils.oom_supervisor import is_memory_exhaustion

            if is_memory_exhaustion(error):
                raise
            warn(error)


def write_csv_with_optional_image(
    frame: Any,
    output: str | Path,
    visualizable: bool,
    render: Callable[[Any, Path], Any],
    warn: Callable[[Path, Exception], Any],
    *,
    filesystem: Any = os,
    validator: Callable[[Path], None] | None = None,
    **csv_options: Any,
) -> None:
    """Write an index-free CSV, then optionally render its sibling PNG.

    Retain the original path checks, string-valued CSV path, caller-specific
    encoding/quoting, small-table limit, and warning-only image failure policy.
    CSV publication is atomic; optional PNG rendering retains caller policy.
    """
    path = prepare_output_path(
        output,
        check_writable=True,
        always_mkdir=True,
        filesystem=filesystem,
    )
    atomic_write(path, lambda staged: frame.to_csv(staged, index=False, **csv_options), validator=validator)
    maybe_render(
        frame,
        visualizable,
        lambda: render(frame, path.with_suffix(".png")),
        lambda error: warn(path, error),
    )
