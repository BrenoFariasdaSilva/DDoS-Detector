"""Shared preprocessing mechanics; callers retain mutation and split policies."""

from collections.abc import Callable
from typing import Any


def sanitize_columns(df: Any, sanitize: Callable) -> None:
    """Apply the established two-stage column normalization in place."""
    df.columns = df.columns.str.strip()
    df.columns = sanitize(df.columns)


def drop_zero_variance_numeric(df: Any, enabled: bool) -> Any:
    """Drop only numeric columns whose population variance is exactly zero."""
    if enabled:
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            variances = df[numeric_cols].var(axis=0, ddof=0)
            zero_var_cols = variances[variances == 0].index.tolist()
            if zero_var_cols:
                df = df.drop(columns=zero_var_cols)
    return df


def drop_nonfinite_rows(df: Any, *, infinity: Any, nan: Any) -> Any:
    """Replace both infinities and drop missing rows without mutating the source.

    Preserve the original index (including gaps), pandas dtype behavior, and
    all-column dropna policy used by the callers. In-place and imputation
    pipelines deliberately retain their own policies.
    """
    return replace_infinities(df, infinity=infinity, nan=nan).dropna()


def replace_infinities(df: Any, *, infinity: Any, nan: Any, inplace: bool = False) -> Any:
    """Normalize both infinities while leaving row selection and frame ownership to the caller."""
    return df.replace([infinity, -infinity], nan, inplace=inplace)
