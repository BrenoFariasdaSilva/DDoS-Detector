"""Build labelled parallel coordinates for categorical search parameters."""

import plotly.graph_objects as go


def parallel_figure(frame, title):
    dimensions = []
    for column in frame.columns:
        if not column.startswith("param: "):
            continue
        levels = sorted(frame[column].unique())
        # Keep the chart readable without silently truncating categories.
        if len(levels) > 50:
            raise ValueError("Too many parameter levels for parallel coordinates; narrow the cohort")
        codes = {value: index for index, value in enumerate(levels)}
        dimensions.append(dict(label=column[7:], values=frame[column].map(codes),
                               tickvals=list(codes.values()), ticktext=levels))
    dimensions.append(dict(label="F1", values=frame.f1_score, range=[0, 1]))
    return go.Figure(go.Parcoords(dimensions=dimensions, line=dict(color=frame.f1_score,
                         colorscale="Viridis", cmin=0, cmax=1, showscale=True)), layout=dict(title=title))
