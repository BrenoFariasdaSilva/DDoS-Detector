"""Shared Streamlit presentation table; analytics never consume its filtered rows."""

import hashlib
import json
from collections.abc import MutableMapping, Sequence

import pandas as pd

from Dashboards.table_query import (
    ColumnFilter,
    page_bounds,
    query_table,
    table_columns,
    table_csv,
)

PAGE_SIZES = (50, 100, 250, 500, 1000, 5000)
OPERATORS = (
    "contains",
    "equals",
    "does not contain",
    "numeric range",
    "blank",
    "not blank",
)


def table_prefix(key: str, columns: Sequence[str]) -> str:
    """Separate state by logical table identity and display schema."""
    payload = json.dumps([key, list(columns)], ensure_ascii=False).encode("utf-8")
    return "table-" + hashlib.sha256(payload).hexdigest() + "-"


def reset_table_state(state: MutableMapping, prefix: str) -> None:
    """Clear only this table's controls, never other tables or user preferences."""
    for name in list(state):
        if isinstance(name, str) and name.startswith(prefix):
            del state[name]


def _column_filters(st, columns, prefix):
    selected = st.multiselect("Filter columns", columns, key=prefix + "filter-columns")
    rules = []
    for column in selected:
        token = str(columns.index(column))
        operator = st.selectbox(f"Filter {column} — operator", OPERATORS, key=prefix + "operator-" + token)
        value = upper = ""
        if operator == "numeric range":
            left, right = st.columns(2)
            value = left.text_input(f"{column} minimum", key=prefix + "minimum-" + token)
            upper = right.text_input(f"{column} maximum", key=prefix + "maximum-" + token)
        elif operator not in {"blank", "not blank"}:
            value = st.text_input(f"Filter {column} — value", key=prefix + "value-" + token)
        rules.append(ColumnFilter(column, operator, value, upper))
    return tuple(rules)


def interactive_table(
    frame: pd.DataFrame,
    *,
    key: str,
    scope: str = "Loaded table",
    default_page_size: int = 1000,
) -> None:
    """Render a bounded, presentation-only table with independent controls.

    Native grid header clicks sort the visible page. Explicit sorting orders the
    full supplied table before pagination. Original exports and charts are owned
    by the calling view and are never changed by this function.
    """
    import streamlit as st
    from Dashboards.theme import THEMES

    data = table_columns(frame)
    columns = list(data.columns)
    if default_page_size not in PAGE_SIZES:
        raise ValueError("Unsupported default page size")
    if not columns:
        st.info("No columns available in this table.")
        return
    prefix = table_prefix(key, columns)
    st.caption(scope + ". Table controls affect presentation only, not charts or scientific analyses.")
    with st.expander("Table controls"):
        st.button(
            "Reset table controls",
            key=prefix + "reset",
            on_click=reset_table_state,
            args=(st.session_state, prefix),
        )
        search = st.text_input(
            "Search table",
            key=prefix + "search",
            help="Literal, case-insensitive search across all columns, including hidden columns.",
        )
        visible = st.multiselect(
            "Visible columns",
            columns,
            default=columns,
            key=prefix + "visible",
            help="Hide columns or reorder them by selecting them in the desired order.",
        )
        rules = _column_filters(st, columns, prefix)
        sort_column = st.selectbox(
            "Sort entire table by",
            [None, *columns],
            format_func=lambda column: "Original order" if column is None else column,
            key=prefix + "sort",
        )
        descending = st.checkbox("Descending order", key=prefix + "descending", disabled=sort_column is None)
        numeric_sort = st.checkbox(
            "Interpret sort values as numbers",
            key=prefix + "numeric",
            disabled=sort_column is None,
            help=(
                "For numbers stored as CSV text. Unparseable or nonfinite values sort "
                "last. Leave off for identifiers and text."
            ),
        )
        size = st.selectbox(
            "Rows per page",
            PAGE_SIZES,
            index=PAGE_SIZES.index(default_page_size),
            key=prefix + "size",
        )
    try:
        matched = query_table(
            data,
            search=search,
            filters=rules,
            sort_column=sort_column,
            descending=descending,
            numeric_sort=numeric_sort,
        )
    except ValueError as error:
        st.warning(f"Invalid table filter: {error}")
        return
    # Reset on query/page-size changes; clamp on a refreshed or smaller snapshot.
    signature = repr((search, rules, sort_column, descending, numeric_sort, size))
    page_key = prefix + "page"
    previous = st.session_state.get(prefix + "query")
    requested = st.session_state.get(page_key, 1) if previous == signature else 1
    page, pages = page_bounds(len(matched), size, requested)
    st.session_state[prefix + "query"] = signature
    if st.session_state.get(page_key) != page:
        st.session_state[page_key] = page
    if pages > 1:
        page = st.number_input("Table page", min_value=1, max_value=pages, step=1, key=page_key)
    st.caption(
        f"Table rows: {len(matched):,} of {len(data):,} | "
        f"Page {page:,} of {pages:,} | {len(visible):,} of {len(columns):,} columns"
    )
    if not visible:
        st.info("Select at least one visible column to display or export this table.")
        return
    if matched.empty:
        st.info("No rows match the table search and filters.")
    else:
        page_frame = matched.loc[:, visible].iloc[(page - 1) * size : page * size]
        # Recreate grid when query/page/visibility changes so client-only sorting
        # cannot silently override a newly requested global order.
        appearance = st.session_state.get("resolved_theme", "light")
        grid_signature = repr((signature, page, visible, appearance)).encode("utf-8")
        grid_key = prefix + "grid-" + hashlib.sha256(grid_signature).hexdigest()
        colors = THEMES[appearance]
        styled = page_frame.style.set_properties(
            **{"background-color": colors.surface, "color": colors.text}  # type: ignore[arg-type]
        )
        st.dataframe(styled, width="stretch", hide_index=True, key=grid_key)
    st.caption(
        "Click grid column headers to sort the current page; use Sort entire table by "
        "to sort across pages. Native grid-only sorting and menu changes are not "
        "included in CSV exports."
    )
    if st.checkbox("Prepare filtered table CSV", key=prefix + "export"):
        st.download_button(
            "Download filtered visible columns (all matching rows)",
            table_csv(matched, visible),
            file_name="table-view.csv",
            mime="text/csv",
            key=prefix + "download",
            on_click="ignore",
        )
