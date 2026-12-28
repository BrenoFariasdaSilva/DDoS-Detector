"""Local Streamlit entry point for the experiment results dashboard."""

import csv
import os
from pathlib import Path

import streamlit as st

from Dashboards.catalog import discover
from Dashboards.discovery_roots import combined_inventory
from Dashboards.configuration import load_config
from Dashboards.incremental_index import discover_incremental
from Dashboards.profiles import PROFILES
from Dashboards.preferences import (
    PAGE_KEY,
    DATASET_KEY,
    APPEARANCE_KEY,
    workspace_preferences,
    mark_workspace_changed,
    mark_appearance_changed,
)
from Dashboards.theme import theme_css
from Dashboards.sections import artifact_section
from Dashboards.table_view import interactive_table
from Dashboards.research.workspace import research_workspace
from Dashboards.research.augmentation_page import augmentation_page
from Dashboards.research.methodology_page import methodology_page
from Dashboards.views import (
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
    root = Path(os.environ.get("DDOS_RESULTS_ROOT", "./Datasets")).expanduser().resolve()

    if not root.is_dir():
        st.html(theme_css("System"))
        st.error("Configured results directory does not exist.")
        return

    results_root = root
    if st.sidebar.button("Refresh result inventory"):
        load_inventory.clear()

    try:
        root, inventory = combined_inventory(
            root,
            os.environ.get("DDOS_EXPLAINABILITY_ROOT", "./Explainability"),
            load_inventory,
            os.environ.get("DDOS_MEMORY_WATCH_ROOT", "./Logs/Memory_Watch"),
        )
    except (OSError, ValueError) as error:
        st.html(theme_css("System"))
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
        "Ablation Studies",
        "Methodology Comparison",
        "Data Augmentation Comparison",
        "Data Explorer",
        "Data Sources",
        "Metric Definitions",
    ]

    try:
        settings = load_config()
    except (OSError, ValueError) as error:
        st.html(theme_css("System"))
        st.error(f"Invalid dashboard configuration: {error}")
        return
    pages = [name for name in pages if name not in settings.hidden_pages]
    if not pages:
        st.html(theme_css("System"))
        st.error("No dashboard pages enabled.")
        return
    datasets = ["All datasets", *sorted({item.dataset for item in inventory.artifacts})]
    with st.sidebar:
        workspace_preferences(pages, datasets)
        st.segmented_control(
            "Appearance",
            ("System", "Light", "Dark"),
            key=APPEARANCE_KEY,
            on_change=mark_appearance_changed,
        )
    st.html(theme_css(st.session_state[APPEARANCE_KEY]))
    if st.session_state.get(PAGE_KEY) == "Overview":
        st.html(
            '<div class="ddos-hero"><div class="ddos-eyebrow">Scientific research workspace</div>'
            '<h1>DDoS-Detector — Experiment Analytics</h1>'
            '<p>Explore experiment results, compare models, and inspect feature selection, '
            'optimization, and synthetic-data analyses.</p></div>'
        )
    elif st.session_state.get(PAGE_KEY) not in {"Data Augmentation Comparison", "Ablation Studies"}:
        st.title("DDoS-Detector — Experiment Analytics")
        st.caption("Read-only scientific experiment results")
    page = st.sidebar.selectbox("Dashboard", pages, key=PAGE_KEY, on_change=mark_workspace_changed)
    st.session_state["research_plot_rows"] = settings.max_plot_rows

    dataset = st.sidebar.selectbox("Dataset scope", datasets, key=DATASET_KEY, on_change=mark_workspace_changed)

    selected = [item for item in inventory.artifacts if dataset == "All datasets" or item.dataset == dataset]

    st.sidebar.caption(f"Active dataset scope: {dataset} ({len(selected)} artifacts)")

    if page == "Ablation Studies":
        from Dashboards.research.ablation_page import ablation_page

        ablation_page(results_root, dataset)
        return

    if page == "Research Workspace":
        research_workspace(root, selected)
        return

    if page == "Data Augmentation Comparison":
        augmentation_page(root, selected, dataset)
        return

    if page == "Methodology Comparison":
        methodology_page(root, selected)
        return

    if page == "Overview":
        overview(selected, key=f"overview:{dataset}")
        return

    st.header(page)

    if page == "Metric Definitions":
        definitions()
        return

    if page == "Data Sources":
        st.metric("Filesystem entries examined", inventory.examined)
        interactive_table(
            inventory_frame(selected),
            key=f"sources:{dataset}",
            scope="Discovered inventory within the selected dataset scope",
        )

        if inventory.errors:
            with st.expander("Discovery errors"):
                for discovery_error in inventory.errors:
                    st.text(discovery_error)

        return

    if page != "Data Explorer":
        producer = next(key for key, profile in PROFILES.items() if profile.title == page)

        st.caption(PROFILES[producer].description)

        selected = [item for item in selected if item.producer == producer]

        if producer == "converter":
            converter_view(selected, key=f"converter:{dataset}")
            history_files = [
                item for item in selected if item.kind == "json" and item.path.endswith(".conversion_meta.json")
            ]
            if history_files and st.checkbox("Analyze recorded conversion history"):
                from Dashboards.research.conversion_history import history_analyses
                from Dashboards.research.render import render_analyses
                from Dashboards.readers import read_json

                try:
                    if len(history_files) > 1000 or sum(item.size_bytes for item in history_files) > 32 * 1024**2:
                        raise ValueError("Narrow dataset scope: conversion history read budget exceeded")
                    st.caption(
                        "Only explicit event IDs are counted; duplicate latest sidecars are not additional attempts."
                    )
                    render_analyses(
                        history_analyses(read_json(root, item.path) for item in history_files),
                        "conversion-history",
                    )
                except (OSError, ValueError) as error:
                    st.error(str(error))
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

    selected = [item for item in selected if category == "All types" or item.kind == category]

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
