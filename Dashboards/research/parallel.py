"""Build labelled parallel coordinates with a dependency-free data contract."""


def parallel_dimensions(frame):
    """Encode categorical levels without importing the optional chart renderer."""
    dimensions = []
    for column in frame.columns:
        if not column.startswith("param: "):
            continue
        levels = sorted(frame[column].unique())
        # Keep the chart readable without silently truncating categories.
        if len(levels) > 50:
            raise ValueError(
                "Too many parameter levels for parallel coordinates; narrow the cohort"
            )
        codes = {value: index for index, value in enumerate(levels)}
        dimensions.append(
            {
                "label": column[7:],
                "values": frame[column].map(codes).tolist(),
                "tickvals": list(codes.values()),
                "ticktext": levels,
            }
        )
    dimensions.append(
        {"label": "F1", "values": frame.f1_score.tolist(), "range": [0, 1]}
    )
    return dimensions


def parallel_figure(frame, title):
    """Render the complete encoded dimensions in the optional dashboard UI."""
    import plotly.graph_objects as go

    return go.Figure(
        go.Parcoords(
            dimensions=parallel_dimensions(frame),
            line={
                "color": frame.f1_score,
                "colorscale": "Viridis",
                "cmin": 0,
                "cmax": 1,
                "showscale": True,
            },
        ),
        layout={"title": title},
    )
