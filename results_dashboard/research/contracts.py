"""Explicit analysis contracts independent of the web application."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Analysis:
    """A named tabular transformation with optional chart semantics."""

    title: str
    frame: pd.DataFrame
    x: str | None = None
    y: str | None = None
    chart: str = "bar"
    color: str | None = None
    note: str = ""


Analyzer = Callable[[pd.DataFrame, object], list[Analysis]]
