"""Shared dashboard colors and presentation-only Plotly styling.

Palette and variable approach adapted from Energy-Usage-Estimator (Apache-2.0).
"""

from dataclasses import dataclass

import plotly.graph_objects as go


@dataclass(frozen=True)
class ThemeColors:
    background: str
    sidebar: str
    surface: str
    surface_alt: str
    text: str
    muted: str
    border: str
    accent: str
    accent_hover: str
    accent_label: str
    tint: str
    grid: str


THEMES = {
    "light": ThemeColors(
        "#F5F9FE",
        "#EAF2FB",
        "#FFFFFF",
        "#EFF6FF",
        "#14283D",
        "#52677F",
        "#CBDCEC",
        "#087FC4",
        "#05669F",
        "#FFFFFF",
        "#DCEFFF",
        "#DDE9F5",
    ),
    "dark": ThemeColors(
        "#0B121C",
        "#121E2C",
        "#142333",
        "#1B3045",
        "#F1F7FF",
        "#B5C8DC",
        "#304A63",
        "#32A9EF",
        "#1385CD",
        "#071B2B",
        "#153A58",
        "#2A4158",
    ),
}


def _variables(colors):
    return "\n".join(f"--ddos-{name.replace('_', '-')}: {value};" for name, value in vars(colors).items())


_RULES = """
:root, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  --background-color: var(--ddos-background);
  --secondary-background-color: var(--ddos-surface);
  --text-color: var(--ddos-text);
  --primary-color: var(--ddos-accent);
  --border-color: var(--ddos-border);
}
:root {color-scheme: var(--ddos-color-scheme);}
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] > section, [data-testid="stMain"] > div {
  background: var(--ddos-background) !important; color: var(--ddos-text) !important;
}
[data-testid="stHeader"], [data-testid="stToolbar"] {
  background: var(--ddos-background) !important; color: var(--ddos-text) !important;
}
[data-testid="stMainMenuButton"] {display: none !important;}
[data-testid="stSidebar"], [data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div, [data-testid="stSidebarUserContent"] {
  background: var(--ddos-sidebar) !important; color: var(--ddos-text) !important;
}
[data-testid="stSidebar"] {border-right: 1px solid var(--ddos-border);}
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
[data-testid="stCollapseSidebarButton"] [data-testid="stIconMaterial"] {
  color: var(--ddos-text) !important;
  -webkit-text-fill-color: var(--ddos-text) !important;
}
[data-testid="stApp"] :is(h1,h2,h3,h4,p,label,li),
[data-testid="stApp"] [data-testid="stMarkdownContainer"] {
  color: var(--ddos-text);
}
[data-testid="stApp"] [data-testid="stCaptionContainer"],
[data-testid="stApp"] small {color: var(--ddos-muted) !important;}
[data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stForm"],
[data-testid="stDataFrame"] {
  background: var(--ddos-surface) !important;
  border: 1px solid var(--ddos-border) !important;
  border-radius: .85rem !important;
}
[data-testid="stMetric"] {padding: 1rem 1.15rem !important;}
[data-testid="stMetricValue"] {color: var(--ddos-text) !important;}
[data-testid="stApp"] :is([data-testid="stTextInputRootElement"],
  [data-testid="stTextAreaRootElement"], [data-testid="stNumberInputContainer"],
  div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
  [data-testid="stSelectbox"] [role="group"],
  [data-testid="stMultiSelect"] [role="group"]) {
  background: var(--ddos-surface) !important;
  color: var(--ddos-text) !important;
  border-color: var(--ddos-border) !important;
}
[data-testid="stApp"] :is(input, textarea, [role="combobox"], [data-testid="stNumberInputField"]),
[data-baseweb="popover"] :is(input, li, span) {
  color: var(--ddos-text) !important;
  -webkit-text-fill-color: var(--ddos-text) !important;
  caret-color: var(--ddos-text) !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
  background: var(--ddos-surface) !important;
  color: var(--ddos-text) !important;
}
[role="listbox"] [role="option"],
[role="listbox"] [role="option"] [data-item-hl] {
  color: var(--ddos-text) !important;
}
[data-testid="stApp"] [data-testid="stMultiSelect"] input::placeholder {
  color: var(--ddos-muted) !important;
  -webkit-text-fill-color: var(--ddos-muted) !important;
}
[data-testid="stApp"] :is([data-testid="stSelectbox"],
  [data-testid="stMultiSelect"]) button[aria-label="Open"] {
  color: var(--ddos-text) !important;
}
[data-testid="stApp"] :is([data-testid^="stBaseButton-secondary"],
  [data-testid="stDownloadButton"] button, [data-testid="stButtonGroup"] [role="radio"],
  [data-testid="stTabs"] [role="tab"]) {
  background: var(--ddos-surface) !important;
  border-color: var(--ddos-border) !important;
  color: var(--ddos-text) !important;
  border-radius: .6rem;
}
[data-testid="stApp"] [data-testid="stBaseButton-primary"] {
  background: var(--ddos-accent) !important;
  border-color: var(--ddos-accent) !important;
  color: var(--ddos-accent-label) !important;
}
[data-testid="stApp"] [data-testid="stBaseButton-primary"]:hover {
  background: var(--ddos-accent-hover) !important;
}
[data-testid="stApp"] :is([data-testid="stButtonGroup"] [aria-checked="true"],
  [data-testid="stTabs"] [aria-selected="true"]) {
  background: var(--ddos-tint) !important;
  color: var(--ddos-accent) !important;
  border-color: var(--ddos-accent) !important;
}
[data-testid="stApp"] :is([data-testid="stAlert"], [role="alert"],
  [data-testid="stCodeBlock"], pre) {
  background: var(--ddos-surface-alt) !important;
  color: var(--ddos-text) !important;
  border: 1px solid var(--ddos-border) !important;
  border-radius: .65rem !important;
}
[data-testid="stApp"] [data-testid="stAlert"] :is(div,p,span),
[data-testid="stApp"] [role="alert"] :is(div,p,span) {
  background-color: transparent !important;
  color: var(--ddos-text) !important;
  -webkit-text-fill-color: var(--ddos-text) !important;
}
[data-testid="stApp"] [data-testid="stExpander"] :is(details,summary) {
  background: var(--ddos-surface) !important; color: var(--ddos-text) !important;
}
[data-testid="stApp"] :is([data-testid="stDataFrame"], [data-testid="stTable"]) * {
  color-scheme: var(--ddos-color-scheme);
}
[data-testid="stApp"] :focus-visible {
  outline: 2px solid var(--ddos-accent) !important; outline-offset: 2px;
}
[data-testid="stApp"] a {color: var(--ddos-accent);}
[data-testid="stApp"] :is(input[type="radio"], input[type="checkbox"]) {
  accent-color: var(--ddos-accent);
}
[data-testid="stApp"] hr {border-color: var(--ddos-border) !important;}
.block-container {max-width: 1430px; padding-top: 2rem; padding-bottom: 3rem;}
.ddos-hero {
  border: 1px solid var(--ddos-border); border-radius: 1rem;
  background: linear-gradient(115deg, var(--ddos-tint), var(--ddos-surface) 75%);
  padding: clamp(1.5rem, 3vw, 2.8rem); margin: .2rem 0 1.5rem;
}
.ddos-hero .ddos-eyebrow {
  color: var(--ddos-accent); font-size: .78rem; font-weight: 800;
  letter-spacing: .12em; text-transform: uppercase; margin-bottom: .8rem;
}
.ddos-hero h1 {color: var(--ddos-text); font-size: clamp(1.7rem, 3vw, 2.6rem);}
.ddos-hero p {color: var(--ddos-muted); max-width: 58rem; margin: 0;}
"""


def theme_css(appearance):
    """Render one invariant stylesheet and a validated appearance marker."""
    if appearance not in ("System", "Light", "Dark"):
        raise ValueError("Invalid dashboard appearance")
    light = _variables(THEMES["light"]) + "\n--ddos-color-scheme: light;"
    dark = _variables(THEMES["dark"]) + "\n--ddos-color-scheme: dark;"
    return (
        "<style>:root {"
        + light
        + "}:root:has(#ddos-active-theme[data-theme=\"Dark\"]) {"
        + dark
        + "}@media (prefers-color-scheme: dark) {:root:has(#ddos-active-theme[data-theme=\"System\"]) {"
        + dark
        + "}}"
        + _RULES
        + "</style>"
        + f'<span id="ddos-active-theme" data-theme="{appearance}" hidden></span>'
    )


def style_chart(figure, theme):
    """Apply presentation colors to a copy; preserve source data and cached figures."""
    if theme not in THEMES:
        raise ValueError("Invalid dashboard chart theme")
    colors = THEMES[theme]
    styled = go.Figure(figure)
    styled.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor=colors.surface,
        plot_bgcolor=colors.surface,
        font=dict(color=colors.text),
        title_font=dict(color=colors.text),
        hoverlabel=dict(bgcolor=colors.surface_alt, font=dict(color=colors.text)),
        legend=dict(font=dict(color=colors.text)),
    )
    styled.update_xaxes(
        gridcolor=colors.grid,
        linecolor=colors.border,
        zerolinecolor=colors.border,
        tickfont_color=colors.muted,
    )
    styled.update_yaxes(
        gridcolor=colors.grid,
        linecolor=colors.border,
        zerolinecolor=colors.border,
        tickfont_color=colors.muted,
    )
    return styled


def plotly_chart(figure, **kwargs):
    """Use the current browser appearance for every live Plotly chart."""
    import streamlit as st

    theme = st.session_state.get("resolved_theme", "light")
    st.plotly_chart(style_chart(figure, theme), theme=None, **kwargs)
