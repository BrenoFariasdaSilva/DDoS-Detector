"""Browser-local workspace choices; no server-side preference files."""

from pathlib import Path

PAGE_KEY = "workspace_page"
DATASET_KEY = "workspace_dataset"
_PENDING = "_workspace_preferences_pending"
_HYDRATED = "_workspace_preferences_hydrated"
_CHANGED = "_workspace_preferences_changed"


def valid_preferences(preferences, pages, datasets):
    """Restore only currently available choices; never accept arbitrary paths."""
    if not isinstance(preferences, dict):
        return {}
    return {
        key: preferences[key]
        for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets))
        if isinstance(preferences.get(key), str) and preferences[key] in options
    }


def prepare_workspace_state(state, pages, datasets):
    """Apply staged preferences on the run that actually creates the widgets."""
    pending = state.get(_PENDING)
    if _PENDING in state:
        del state[_PENDING]
    if not state.get(_CHANGED, False):
        for key, choice in valid_preferences(pending, pages, datasets).items():
            state[key] = choice
    for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets)):
        if state.get(key) not in options:
            state[key] = options[0]


def stage_workspace_restore(state, value, pages, datasets):
    """Keep restoration outside widget state until the next complete run."""
    if (
        state.get(_HYDRATED, False)
        or not isinstance(value, dict)
        or value.get("kind") != "restore"
    ):
        return False
    if not state.get(_CHANGED, False):
        state[_PENDING] = valid_preferences(value.get("preferences"), pages, datasets)
    state[_HYDRATED] = True
    return True


def workspace_preferences(pages, datasets):
    """Hydrate before constructing widgets, then persist browser-local changes."""
    import streamlit as st
    from streamlit.components.v1 import declare_component

    component = declare_component(
        "ddos_workspace_preferences",
        path=str(Path(__file__).with_name("preferences_frontend")),
    )
    state = st.session_state
    prepare_workspace_state(state, pages, datasets)
    value = component(
        mode="write" if state.get(_HYDRATED, False) else "read",
        preferences={key: state[key] for key in (PAGE_KEY, DATASET_KEY)},
        key="ddos_workspace_preferences",
        default=None,
    )
    if stage_workspace_restore(state, value, pages, datasets):
        st.rerun()


def mark_workspace_changed():
    """Do not override user actions with a late browser hydration message."""
    import streamlit as st

    st.session_state[_CHANGED] = True
