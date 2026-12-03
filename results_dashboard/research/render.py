"""Render the selected registered analysis, independently of producer loading."""

import plotly.express as px
import streamlit as st

from results_dashboard.analytics import export_csv
from results_dashboard.research.contracts import Analysis
from results_dashboard.research.exports import figure_bytes, latex_table


def render_analyses(analyses: list[Analysis], key: str) -> None:
    """Display one selected analysis; avoid drawing every figure on each rerun."""
    available = [analysis for analysis in analyses if not analysis.frame.empty]
    if not available:
        st.info("No supported scientific observations in the selected artifact.")
        return
    titles = [analysis.title for analysis in available]
    selected = st.selectbox("Scientific dashboard", titles, key=f"analysis-{key}")
    analysis = available[titles.index(selected)]
    if analysis.note:
        st.caption(analysis.note)
    frame = analysis.frame
    st.dataframe(frame, width="stretch")
    if analysis.x and analysis.y and {analysis.x, analysis.y}.issubset(frame.columns):
        data = frame.head(st.session_state.get("research_plot_rows", 5000))
        if len(frame) > len(data):
            st.warning(
                f"Chart shows the first {len(data):,} analytical rows; table is not sampled further."
            )
        builder = {
            "bar": px.bar,
            "line": px.line,
            "scatter": px.scatter,
            "box": px.box,
        }.get(analysis.chart, px.scatter)
        if analysis.chart == "heatmap":
            matrix = data.set_index("true_label")
            figure = px.imshow(
                matrix,
                labels={"x": "Predicted class", "y": "True class"},
                title=analysis.title,
            )
        else:
            figure = builder(
                data,
                x=analysis.x,
                y=analysis.y,
                color=analysis.color,
                title=analysis.title,
            )
        theme = st.session_state.get("research_theme", "auto")
        if theme != "auto":
            figure.update_layout(
                template="plotly_dark" if theme == "dark" else "plotly_white"
            )
        st.plotly_chart(
            figure,
            theme="streamlit" if theme == "auto" else None,
            width="stretch",
            key=f"plot-{key}",
        )
        with st.expander("Publication figure export"):
            format_name = st.selectbox(
                "Figure format", ["png", "svg", "pdf"], key=f"format-{key}"
            )
            if st.button("Prepare static figure", key=f"prepare-{key}"):
                try:
                    content = figure_bytes(figure, format_name)
                    st.download_button(
                        "Download figure",
                        content,
                        f"figure.{format_name}",
                        key=f"figure-{key}",
                    )
                except (ValueError, RuntimeError, OSError, ImportError) as error:
                    st.error(
                        f"Static export unavailable: {error}. Install Kaleido and Chrome in the dashboard environment."
                    )
    if st.button("Prepare LaTeX table", key=f"latex-{key}"):
        st.download_button(
            "Download LaTeX table",
            latex_table(frame),
            "analysis.tex",
            key=f"tex-download-{key}",
        )
    st.download_button(
        "Download analytical CSV",
        export_csv(frame.columns, frame.itertuples(index=False, name=None)),
        file_name="analysis.csv",
        key=f"download-{key}",
    )
