"""Render the selected registered analysis, independently of producer loading."""

import pandas as pd
import plotly.express as px
import streamlit as st

from Dashboards.analytics import export_csv
from Dashboards.research.contracts import Analysis
from Dashboards.research.exports import figure_bytes, latex_table, publication_bundle
from Dashboards.research.pagination import page_slice, plot_sample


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
    figure = None
    page_size = 1000
    if len(frame) > page_size:
        pages = (len(frame) + page_size - 1) // page_size
        page = st.number_input(
            "Analytical table page", 1, pages, key=f"page-{key}-{selected}"
        )
        st.caption(
            f"Page {page} of {pages}; exports contain the full analytical table."
        )
        st.dataframe(page_slice(frame, page, page_size), width="stretch")
    else:
        st.dataframe(frame, width="stretch")
    if analysis.x and analysis.y and {analysis.x, analysis.y}.issubset(frame.columns):
        data = (
            frame
            if analysis.chart in {"heatmap", "matrix"}
            else plot_sample(frame, st.session_state.get("research_plot_rows", 5000))
        )
        if len(frame) > len(data):
            st.warning(
                f"Chart shows {len(data):,} evenly spaced analytical rows; exports remain complete."
            )
        builder = {
            "bar": px.bar,
            "line": px.line,
            "scatter": px.scatter,
            "box": px.box,
        }.get(analysis.chart, px.scatter)
        if analysis.chart == "critical_difference":
            from Dashboards.research.critical_difference import (
                critical_difference_figure,
            )

            figure = critical_difference_figure(frame, analysis.title)
        elif analysis.chart == "parallel":
            from Dashboards.research.parallel import parallel_figure

            try:
                figure = parallel_figure(data, analysis.title)
            except ValueError as error:
                st.warning(
                    f"Parallel-coordinate chart unavailable: {error}. The analytical table and exports remain available."
                )
        elif analysis.chart in {"heatmap", "matrix"}:
            matrix = data.set_index(analysis.x)
            figure = px.imshow(
                matrix,
                labels={"x": "Predicted class", "y": "True class"}
                if analysis.chart == "heatmap"
                else {"x": "Feature", "y": "Component"},
                title=analysis.title,
            )
        else:
            errors = {}
            interval_columns = {
                "Mean": ("95% CI Lower", "95% CI Upper"),
                "mean_quality": ("quality_ci_lower", "quality_ci_upper"),
                "mean": ("ci_lower", "ci_upper"),
            }
            bounds = interval_columns.get(analysis.y)
            if (
                analysis.chart == "scatter"
                and bounds
                and set(bounds).issubset(data.columns)
            ):
                data = data.copy()
                center = pd.to_numeric(data[analysis.y], errors="coerce")
                data["__ci_minus"] = (
                    center - pd.to_numeric(data[bounds[0]], errors="coerce")
                ).clip(lower=0)
                data["__ci_plus"] = (
                    pd.to_numeric(data[bounds[1]], errors="coerce") - center
                ).clip(lower=0)
                errors = {"error_y": "__ci_plus", "error_y_minus": "__ci_minus"}
            figure = builder(
                data,
                x=analysis.x,
                y=analysis.y,
                color=analysis.color,
                title=analysis.title,
                **({"barmode": "group"} if analysis.chart == "bar" else {}),
                **errors,
            )
        if figure is not None:
            st.plotly_chart(
                figure, theme="streamlit", width="stretch", key=f"plot-{key}"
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
    with st.expander("Publication bundle (table, metadata and displayed figure)"):
        include_static = st.checkbox(
            "Include a static PNG", key=f"bundle-static-{key}", disabled=figure is None
        )
        if st.button("Prepare publication ZIP", key=f"bundle-prepare-{key}"):
            try:
                content = publication_bundle(
                    analysis,
                    key,
                    figure,
                    "png" if include_static and figure is not None else None,
                )
                st.download_button(
                    "Download publication ZIP",
                    content,
                    "publication.zip",
                    key=f"bundle-download-{key}",
                    on_click="ignore",
                )
            except (ValueError, RuntimeError, OSError, ImportError) as error:
                st.error(str(error))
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
