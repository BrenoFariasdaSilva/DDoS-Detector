"""Shared dataset decoding and tabular column validation primitives."""

from collections.abc import Callable
from typing import Any


def read_scipy_arff(input_path: Any, loader: Callable, dataframe: Callable) -> Any:
    """Convert scipy's structured array and decode UTF-8 byte cells."""
    data, _ = loader(input_path)
    df = dataframe(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
    return df


def read_liac_arff(input_path: Any, loader: Callable, dataframe: Callable, index: Callable) -> Any:
    """Decode the liac-arff mapping using its original UTF-8 file policy."""
    with open(input_path, "r", encoding="utf-8") as stream:
        data = loader(stream)
    return dataframe(data["data"], columns=index([attr[0] for attr in data["attributes"]]))


def validate_tabular_columns(df: Any, error_message: str, *, normalize: Callable | None = None) -> Any:
    """Strip column whitespace, optionally normalize names, and require two columns.

    Returns the same DataFrame on success. Caller retains its logging and loading policy.
    """
    df.columns = df.columns.str.strip()
    if normalize is not None:
        df.columns = [normalize(col) for col in df.columns]
    if df.shape[1] < 2:
        print(error_message)
        return None
    return df
