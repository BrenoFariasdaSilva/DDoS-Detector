"""Read-only, headless query operations for dashboard presentation tables."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import pandas as pd

from Dashboards.analytics import export_csv


@dataclass(frozen=True)
class ColumnFilter:
    """One literal text, missing-value or numeric interval predicate."""

    column: str
    operator: str
    value: str = ""
    upper: str = ""


def table_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Give the display copy unique string labels, even for mixed/duplicate headers."""
    labels = []
    used = set()
    for original in frame.columns:
        base = str(original) or "(unnamed)"
        label = base
        counter = 2
        while label in used:
            label = f"{base} [{counter}]"
            counter += 1
        labels.append(label)
        used.add(label)
    result = frame.copy(deep=False)
    result.columns = labels
    return result


def _text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.casefold()


def _numbers(series: pd.Series) -> pd.Series:
    numbers = pd.to_numeric(series.astype("string"), errors="coerce")
    return numbers.where(numbers.map(lambda x: pd.notna(x) and isfinite(x)))


def _bound(value: str) -> float | None:
    if not value.strip():
        return None
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError("Numeric bounds must be finite numbers.") from error
    if not isfinite(number):
        raise ValueError("Numeric bounds must be finite numbers.")
    return number


def _predicate(series: pd.Series, rule: ColumnFilter) -> pd.Series:
    if rule.operator == "numeric range":
        lower, upper = _bound(rule.value), _bound(rule.upper)
        if lower is None and upper is None:
            return pd.Series(True, index=series.index)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("Minimum cannot exceed maximum.")
        numbers = _numbers(series)
        mask = numbers.notna()
        if lower is not None:
            mask &= numbers.ge(lower)
        if upper is not None:
            mask &= numbers.le(upper)
        return mask.fillna(False)
    text = _text(series)
    blank = text.isna() | text.str.strip().eq("").fillna(False)
    if rule.operator == "blank":
        return blank
    if rule.operator == "not blank":
        return ~blank
    if rule.operator not in {"contains", "equals", "does not contain"}:
        raise ValueError(f"Unsupported filter operator: {rule.operator}")
    if not rule.value:
        return pd.Series(True, index=series.index)
    needle = rule.value.casefold()
    if rule.operator == "equals":
        return text.eq(needle).fillna(False)
    match = text.str.contains(needle, regex=False, na=False)
    return (~match & ~blank) if rule.operator == "does not contain" else match


def query_table(
    frame: pd.DataFrame,
    *,
    search: str = "",
    filters: tuple[ColumnFilter, ...] = (),
    sort_column: str | None = None,
    descending: bool = False,
    numeric_sort: bool = False,
) -> pd.DataFrame:
    """Search OR across columns, AND filters, then stable-sort all matching rows.

    Literal case-insensitive search includes hidden columns. Missing values are
    never imputed. Numeric sorting is explicit for string-encoded CSV numbers.
    A positional index prevents duplicate source indices from duplicating rows.
    """
    result = table_columns(frame).reset_index(drop=True)
    if search:
        matches = pd.Series(False, index=result.index)
        for column in result.columns:
            matches |= _text(result[column]).str.contains(
                search.casefold(), regex=False, na=False
            )
        result = result.loc[matches]
    for rule in filters:
        if rule.column not in result.columns:
            raise ValueError(f"Unknown filter column: {rule.column}")
        result = result.loc[_predicate(result[rule.column], rule)]
    if sort_column is not None:
        if sort_column not in result.columns:
            raise ValueError(f"Unknown sort column: {sort_column}")
        values = result[sort_column]
        if numeric_sort:
            order = _numbers(values)
        elif pd.api.types.is_numeric_dtype(
            values
        ) or pd.api.types.is_datetime64_any_dtype(values):
            order = values
        else:
            order = _text(values)
        indices = order.sort_values(
            ascending=not descending, kind="stable", na_position="last"
        ).index
        result = result.loc[indices]
    return result


def page_bounds(total: int, size: int, requested: int) -> tuple[int, int]:
    """Clamp stale page selections when filtering or changing page size."""
    if total < 0 or size < 1:
        raise ValueError("Invalid table pagination bounds")
    pages = max(1, (total + size - 1) // size)
    return min(max(1, requested), pages), pages


def table_csv(matched: pd.DataFrame, visible: Sequence[str]) -> bytes:
    """Export every matched row in server query order, never just the grid page."""
    if not visible or len(set(visible)) != len(visible):
        raise ValueError("Select unique visible columns for export")
    projected = matched.loc[:, list(visible)]
    return export_csv(projected.columns, projected.itertuples(index=False, name=None))
