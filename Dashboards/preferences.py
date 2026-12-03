"""Browser-local workspace choices; no server-side preference files."""

from pathlib import Path

PAGE_KEY = "workspace_page"
DATASET_KEY = "workspace_dataset"


def valid_preferences(preferences, pages, datasets):
    """Restore only currently available choices; never accept arbitrary paths."""
    if not isinstance(preferences, dict):
        return {}
    return {key: preferences[key] for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets))
            if isinstance(preferences.get(key), str) and preferences[key] in options}


def workspace_preferences(pages, datasets):
    """Hydrate before constructing widgets, and write only on subsequent reruns."""
    import streamlit as st
    from streamlit.components.v1 import declare_component

    component = declare_component("ddos_workspace_preferences", path=str(Path(__file__).with_name("preferences_frontend")))
    state = st.session_state
    for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets)):
        if state.get(key) not in options:
            state[key] = options[0]
    hydrated = state.get("_workspace_preferences_hydrated", False)
    value = component(mode="write" if hydrated else "read",
                      preferences={key: state[key] for key in (PAGE_KEY, DATASET_KEY)},
                      key="ddos_workspace_preferences", default=None)
    if not hydrated and isinstance(value, dict) and value.get("kind") == "restore":
        if not state.get("_workspace_preferences_changed", False):
            for key, choice in valid_preferences(value.get("preferences"), pages, datasets).items():
                state[key] = choice
        state["_workspace_preferences_hydrated"] = True
        st.rerun()


def mark_workspace_changed():
    """Do not override user actions with a late browser hydration message."""
    import streamlit as st

    st.session_state["_workspace_preferences_changed"] = True
