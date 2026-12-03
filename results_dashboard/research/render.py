"""Render the selected registered analysis, independently of producer loading."""

import plotly.express as px
import streamlit as st

from results_dashboard.analytics import export_csv
from results_dashboard.research.contracts import Analysis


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
        data = frame.head(5000)
        if len(frame) > len(data):
            st.warning("Chart shows the first 5,000 analytical rows; table is not sampled further.")
        builder = {"bar": px.bar, "line": px.line, "scatter": px.scatter, "box": px.box}.get(analysis.chart, px.scatter)
        if analysis.chart == "heatmap":
            matrix = data.set_index("true_label")
            figure = px.imshow(matrix, labels={"x": "Predicted class", "y": "True class"}, title=analysis.title)
        else:
            figure = builder(data, x=analysis.x, y=analysis.y, color=analysis.color, title=analysis.title)
        st.plotly_chart(figure, width="stretch", key=f"plot-{key}")
    st.download_button("Download analytical CSV", export_csv(frame.columns, frame.itertuples(index=False, name=None)), file_name="analysis.csv", key=f"download-{key}")
