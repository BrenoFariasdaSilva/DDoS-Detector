"""Browser-local workspace choices; no server-side preference files."""

from pathlib import Path

PAGE_KEY = "workspace_page"
DATASET_KEY = "workspace_dataset"
APPEARANCE_KEY = "appearance"
RESOLVED_THEME_KEY = "resolved_theme"
_SYSTEM_THEME = "_system_theme"
_PENDING = "_workspace_preferences_pending"
_HYDRATED = "_workspace_preferences_hydrated"
_CHANGED = "_workspace_preferences_changed"


def valid_preferences(preferences, pages, datasets):
    """Restore only currently available choices; never accept arbitrary paths."""
    if not isinstance(preferences, dict):
        return {}
    return {
        key: preferences[key]
        for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets), (APPEARANCE_KEY, ("System", "Light", "Dark")))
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
    for key, options in ((PAGE_KEY, pages), (DATASET_KEY, datasets), (APPEARANCE_KEY, ("System", "Light", "Dark"))):
        if state.get(key) not in options:
            state[key] = options[0]


def stage_workspace_restore(state, value, pages, datasets):
    """Keep restoration outside widget state until the next complete run."""
    if isinstance(value, dict) and value.get("kind") == "system":
        system_theme = value.get("resolved_theme")
        if system_theme in ("light", "dark") and system_theme != state.get(_SYSTEM_THEME):
            state[_SYSTEM_THEME] = system_theme
            if state.get(APPEARANCE_KEY) == "System":
                state[RESOLVED_THEME_KEY] = system_theme
                return True
        return False
    if state.get(_HYDRATED, False) or not isinstance(value, dict) or value.get("kind") != "restore":
        return False
    if not state.get(_CHANGED, False):
        state[_PENDING] = valid_preferences(value.get("preferences"), pages, datasets)
    system_theme = value.get("resolved_theme")
    if system_theme in ("light", "dark"):
        state[_SYSTEM_THEME] = system_theme
        choice = state.get(APPEARANCE_KEY, "System")
        if not state.get(_CHANGED, False):
            choice = state[_PENDING].get(APPEARANCE_KEY, choice)
        state[RESOLVED_THEME_KEY] = system_theme if choice == "System" else choice.lower()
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
        preferences={key: state[key] for key in (PAGE_KEY, DATASET_KEY, APPEARANCE_KEY)},
        key="ddos_workspace_preferences",
        default=None,
    )
    if stage_workspace_restore(state, value, pages, datasets):
        st.rerun()


def mark_workspace_changed():
    """Do not override user actions with a late browser hydration message."""
    import streamlit as st

    st.session_state[_CHANGED] = True


def mark_appearance_changed():
    """Keep chart colors synchronized with an explicit appearance choice."""
    import streamlit as st

    st.session_state[_CHANGED] = True
    choice = st.session_state[APPEARANCE_KEY]
    st.session_state[RESOLVED_THEME_KEY] = (
        st.session_state.get(_SYSTEM_THEME, "light") if choice == "System" else choice.lower()
    )
