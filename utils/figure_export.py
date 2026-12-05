"""Shared minimum-size figure export without changing plotting backends."""

from __future__ import annotations

from typing import Any


def ensure_figure_min_4k_and_save(
    pyplot: Any,
    fig: Any = None,
    path: Any = None,
    dpi: float | None = None,
    /,
    **kwargs: Any,
) -> None:
    """Resize to at least 3840×2160 pixels and close after save attempts."""
    fig = fig or pyplot.gcf()
    effective_dpi = dpi if dpi is not None else fig.get_dpi()
    width_inch, height_inch = fig.get_size_inches()
    if width_inch * effective_dpi < 3840 or height_inch * effective_dpi < 2160:
        new_w = max(width_inch, 3840.0 / effective_dpi)
        new_h = max(height_inch, 2160.0 / effective_dpi)
        fig.set_size_inches(new_w, new_h)
    save_kwargs = dict(kwargs)
    if dpi is not None:
        save_kwargs["dpi"] = dpi
    if path is None:
        raise ValueError("path must be provided to save the figure")
    try:
        fig.savefig(path, **save_kwargs)
    finally:
        pyplot.close(fig)
