"""Presentation-only table query contracts; no UI dependencies required."""

import ast
import csv
import io
from pathlib import Path

import pandas as pd
import pytest

from Dashboards.table_query import (
    ColumnFilter,
    page_bounds,
    query_table,
    table_columns,
    table_csv,
)
from Dashboards.table_view import reset_table_state, table_prefix


def test_literal_search_hidden_columns_and_duplicate_indices():
    frame = pd.DataFrame(
        {"name": ["[A]", "b", None], "secret": ["x", "[a]", "a"]},
        index=[1, 1, 1],
    )
    assert query_table(frame, search="[a]")["name"].tolist() == ["[A]", "b"]
    assert query_table(frame, search=".*").empty
    assert frame.index.tolist() == [1, 1, 1]


def test_combined_filters_sort_before_page_and_preserve_source():
    frame = pd.DataFrame(
        {
            "model": ["RF", "rf", "LR", "RF", "RF"],
            "score": ["10", "2", "20", "bad", None],
        }
    )
    original = frame.copy(deep=True)
    rows = query_table(
        frame,
        filters=(
            ColumnFilter("model", "equals", "rf"),
            ColumnFilter("score", "numeric range", "2", "10"),
        ),
        sort_column="score",
        descending=True,
        numeric_sort=True,
    )
    assert rows["score"].tolist() == ["10", "2"]
    pd.testing.assert_frame_equal(frame, original)


def test_sort_numeric_text_stability_and_missing_last():
    frame = pd.DataFrame({"v": ["10", "2", "2", "inf", None], "row": list(range(5))})
    ascending = query_table(frame, sort_column="v", numeric_sort=True)
    descending = query_table(frame, sort_column="v", numeric_sort=True, descending=True)
    assert ascending["row"].tolist() == [1, 2, 0, 3, 4]
    assert descending["row"].tolist() == [0, 1, 2, 3, 4]
    assert query_table(frame, sort_column="v")["row"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "operator,expected",
    [
        ("blank", [1, 2]),
        ("not blank", [0, 3]),
        ("does not contain", [3]),
        ("contains", [0]),
    ],
)
def test_missing_and_literal_filters(operator, expected):
    frame = pd.DataFrame({"v": ["ABC", "  ", None, "xyz"], "row": list(range(4))})
    result = query_table(frame, filters=(ColumnFilter("v", operator, "a"),))
    assert result["row"].tolist() == expected


@pytest.mark.parametrize(
    "lower,upper", [("NaN", ""), ("abc", ""), ("", "inf"), ("9", "2")]
)
def test_invalid_numeric_bounds_rejected(lower, upper):
    with pytest.raises(ValueError):
        query_table(
            pd.DataFrame({"v": [1]}),
            filters=(ColumnFilter("v", "numeric range", lower, upper),),
        )


def test_unique_headers_without_mutation():
    frame = pd.DataFrame([[1, 2, 3, 4]], columns=[1, "1", "1 [2]", ""])
    result = table_columns(frame)
    assert result.columns.is_unique
    assert result.iloc[0].tolist() == [1, 2, 3, 4]
    assert list(frame.columns) == [1, "1", "1 [2]", ""]


def test_page_bounds_clamp_and_empty():
    assert page_bounds(101, 100, 8) == (2, 2)
    assert page_bounds(0, 100, 8) == (1, 1)
    assert page_bounds(300, 100, 0) == (1, 3)


def test_widget_namespace_and_reset_isolation():
    a = table_prefix("first", ["a", "b"])
    b = table_prefix("second", ["a", "b"])
    assert a != b != table_prefix("second", ["b", "a"])
    state = {
        a + "search": "test",
        a + "page": 2,
        b + "search": "other",
        "theme": "dark",
    }
    reset_table_state(state, a)
    assert state == {b + "search": "other", "theme": "dark"}


def test_export_all_matches_in_server_order_with_visible_columns():
    frame = pd.DataFrame(
        {"hidden": ["RF"] * 120, "score": list(range(120)), "note": ["=1+1"] * 120}
    )
    matched = query_table(frame, search="rf", sort_column="score", descending=True)
    content = table_csv(matched, ["note", "score"]).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(content)))
    assert rows[0] == ["note", "score"]
    assert len(rows) == 121
    assert rows[1] == ["'=1+1", "119"]
    assert rows[-1] == ["'=1+1", "0"]
    assert list(frame.columns) == ["hidden", "score", "note"]


def test_sort_typed_numeric_and_timestamp():
    frame = pd.DataFrame(
        {
            "num": [10, 2, 1],
            "date": pd.to_datetime(
                ["2024-01-03", "2024-01-01", "2024-01-02"], utc=True
            ),
        }
    )
    assert query_table(frame, sort_column="num").num.tolist() == [1, 2, 10]
    assert query_table(frame, sort_column="date").num.tolist() == [2, 1, 10]


def test_empty_and_structured_values_are_safe():
    frame = pd.DataFrame({"data": [{"a": "Value"}, ["second"], None]})
    assert len(query_table(frame, search="value")) == 1
    assert len(query_table(frame, search="second")) == 1
    assert query_table(frame.iloc[:0], search="x").empty


def test_large_supplied_table_queries_beyond_first_page():
    frame = pd.DataFrame(
        {"row": range(50003), "label": ["ordinary"] * 50000 + ["target"] * 3}
    )
    result = query_table(frame, search="target", sort_column="row", descending=True)
    assert result.row.tolist() == [50002, 50001, 50000]
    assert page_bounds(len(frame), 1000, 51) == (51, 51)
    assert len(frame) == 50003


def test_all_streamlit_table_rendering_uses_shared_renderer():
    root = Path(__file__).resolve().parents[1] / "Dashboards"
    callers = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr in {"dataframe", "table", "data_editor"}
            ):
                callers.append(path.relative_to(root).as_posix())
    assert callers == ["table_view.py"]
