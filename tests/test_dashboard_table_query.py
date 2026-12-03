"""Presentation-only table query contracts; no UI dependencies required."""

import pandas as pd
import pytest

from Dashboards.table_query import ColumnFilter, page_bounds, query_table, table_columns


def test_literal_search_hidden_columns_and_duplicate_indices():
    frame = pd.DataFrame({"name": ["[A]", "b", None], "secret": ["x", "[a]", "a"]}, index=[1, 1, 1])
    assert query_table(frame, search="[a]")["name"].tolist() == ["[A]", "b"]
    assert query_table(frame, search=".*").empty
    assert frame.index.tolist() == [1, 1, 1]


def test_combined_filters_sort_before_page_and_preserve_source():
    frame = pd.DataFrame({"model": ["RF", "rf", "LR", "RF", "RF"], "score": ["10", "2", "20", "bad", None]})
    original = frame.copy(deep=True)
    rows = query_table(frame, filters=(ColumnFilter("model", "equals", "rf"), ColumnFilter("score", "numeric range", "2", "10")), sort_column="score", descending=True, numeric_sort=True)
    assert rows["score"].tolist() == ["10", "2"]
    pd.testing.assert_frame_equal(frame, original)


def test_sort_numeric_text_stability_and_missing_last():
    frame = pd.DataFrame({"v": ["10", "2", "2", "inf", None], "row": list(range(5))})
    assert query_table(frame, sort_column="v", numeric_sort=True)["row"].tolist() == [1, 2, 0, 3, 4]
    assert query_table(frame, sort_column="v", numeric_sort=True, descending=True)["row"].tolist() == [0, 1, 2, 3, 4]
    assert query_table(frame, sort_column="v")["row"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("operator,expected", [("blank", [1, 2]), ("not blank", [0, 3]), ("does not contain", [3]), ("contains", [0])])
def test_missing_and_literal_filters(operator, expected):
    frame = pd.DataFrame({"v": ["ABC", "  ", None, "xyz"], "row": list(range(4))})
    assert query_table(frame, filters=(ColumnFilter("v", operator, "a"),))["row"].tolist() == expected


@pytest.mark.parametrize("lower,upper", [("NaN", ""), ("abc", ""), ("", "inf"), ("9", "2")])
def test_invalid_numeric_bounds_rejected(lower, upper):
    with pytest.raises(ValueError):
        query_table(pd.DataFrame({"v": [1]}), filters=(ColumnFilter("v", "numeric range", lower, upper),))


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
    from Dashboards.table_view import reset_table_state, table_prefix

    a = table_prefix("first", ["a", "b"])
    b = table_prefix("second", ["a", "b"])
    assert a != b != table_prefix("second", ["b", "a"])
    state = {a + "search": "test", a + "page": 2, b + "search": "other", "theme": "dark"}
    reset_table_state(state, a)
    assert state == {b + "search": "other", "theme": "dark"}
