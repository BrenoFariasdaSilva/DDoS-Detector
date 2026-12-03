"""Local Streamlit entry point for the experiment results dashboard."""

import csv
import os
from pathlib import Path

import streamlit as st

from results_dashboard.catalog import discover
from results_dashboard.configuration import load_config
from results_dashboard.incremental_index import discover_incremental
from results_dashboard.profiles import PROFILES
from results_dashboard.sections import artifact_section
from results_dashboard.research.workspace import research_workspace
from results_dashboard.views import (
    artifact_view,
    converter_view,
    definitions,
    inventory_frame,
    overview,
)

st.set_page_config(
    page_title="DDoS-Detector Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(ttl=15, max_entries=4, show_spinner=False)
def load_inventory(root: str):
    """Cache metadata discovery briefly, never experiment contents."""
    try:
        return discover_incremental(Path(root))
    except (OSError, ValueError):
        return discover(Path(root))


def main() -> None:
    """Render the currently selected dashboard."""
    root = (
        Path(os.environ.get("DDOS_RESULTS_ROOT", "./Datasets")).expanduser().resolve()
    )

    st.title("DDoS-Detector — Experiment Analytics")
    st.caption("Read-only scientific experiment results")

    if not root.is_dir():
        st.error("Configured results directory does not exist.")
        return

    if st.sidebar.button("Refresh result inventory"):
        load_inventory.clear()

    try:
        inventory = load_inventory(str(root))
    except (OSError, ValueError) as error:
        st.error(str(error))
        return

    if inventory.truncated:
        st.warning("File discovery reached its configured scan limit.")

    if inventory.errors:
        st.warning(f"{len(inventory.errors)} recorded file discovery errors.")

    pages = [
        "Overview",
        *[profile.title for profile in PROFILES.values()],
        "Research Workspace",
        "Data Explorer",
        "Data Sources",
        "Metric Definitions",
    ]

    try:
        settings = load_config()
    except (OSError, ValueError) as error:
        st.error(f"Invalid dashboard configuration: {error}")
        return
    pages = [name for name in pages if name not in settings.hidden_pages]
    if not pages:
        st.error("No dashboard pages enabled.")
        return
    page = st.sidebar.selectbox("Dashboard", pages)
    theme_options = ["auto", "light", "dark"]
    st.session_state["research_theme"] = st.sidebar.selectbox(
        "Research chart theme", theme_options, index=theme_options.index(settings.theme)
    )
    st.session_state["research_plot_rows"] = settings.max_plot_rows

    datasets = sorted({item.dataset for item in inventory.artifacts})

    dataset = st.sidebar.selectbox(
        "Dataset scope",
        ["All datasets", *datasets],
    )

    selected = [
        item
        for item in inventory.artifacts
        if dataset == "All datasets" or item.dataset == dataset
    ]

    if page == "Research Workspace":
        research_workspace(root, selected)
        return

    if page == "Overview":
        overview(selected)
        return

    st.header(page)

    if page == "Metric Definitions":
        definitions()
        return

    if page == "Data Sources":
        st.metric("Filesystem entries examined", inventory.examined)
        st.dataframe(
            inventory_frame(selected),
            width="stretch",
        )

        if inventory.errors:
            with st.expander("Discovery errors"):
                for error in inventory.errors:
                    st.text(error)

        return

    if page != "Data Explorer":
        producer = next(
            key for key, profile in PROFILES.items() if profile.title == page
        )

        st.caption(PROFILES[producer].description)

        selected = [item for item in selected if item.producer == producer]

        if producer == "converter":
            converter_view(selected)
            selected = [item for item in selected if item.kind == "json"]
            if not selected:
                return

    selected = [item for item in selected if item.kind != "inventory"]

    if not selected:
        st.info("No supported artifacts available for this selection.")
        return

    sections = sorted({artifact_section(item) for item in selected})
    section = st.selectbox(
        "Analysis section",
        ["All sections", *sections],
    )

    if section != "All sections":
        selected = [item for item in selected if artifact_section(item) == section]

    category = st.selectbox(
        "Artifact type",
        ["All types", *sorted({item.kind for item in selected})],
    )

    selected = [
        item for item in selected if category == "All types" or item.kind == category
    ]

    if not selected:
        return

    st.caption(f"{len(selected):,} available result artifacts")

    artifact = st.selectbox(
        "Result artifact",
        selected,
        format_func=lambda item: item.path,
    )

    try:
        artifact_view(root, artifact)
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Cannot display the selected artifact: {error}")


if __name__ == "__main__":
    main()
