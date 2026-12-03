"""Bounded UI cache for explicitly requested complete-snapshot projections."""

import streamlit as st

from Dashboards.research.full_summary import grouped_full_summary
from Dashboards.research.projected_page import projected_page


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def prepared_page(content, relative, columns, page):
    """Cache only a bounded projected result, keyed by exact source bytes."""
    return projected_page(content, relative, columns, page)


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def prepared_summary(content, relative, metric, producer, group_by):
    """Avoid repeating the full bounded scan on unrelated table widget reruns."""
    return grouped_full_summary(
        content, relative, metric, producer=producer, group_by=group_by
    )
