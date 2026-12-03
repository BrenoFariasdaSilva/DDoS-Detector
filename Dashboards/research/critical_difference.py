"""Nemenyi critical-difference diagrams for complete-block rank comparisons."""

import math
from scipy.stats import studentized_range


def critical_difference_table(ranks, blocks, alpha=0.05):
    """Return asymptotic Nemenyi CD for mean ranks (lower is better)."""
    k = len(ranks)
    if k < 3 or blocks < 3 or not 0 < alpha < 1:
        raise ValueError(
            "Critical difference requires at least three models and blocks"
        )
    values = ranks.mean_rank.astype(float)
    if not values.between(1, k).all() or not math.isclose(
        float(values.sum()), k * (k + 1) / 2, rel_tol=1e-8
    ):
        raise ValueError("Invalid complete-block mean ranks")
    cd = float(
        studentized_range.ppf(1 - alpha, k, float("inf"))
        * math.sqrt(k * (k + 1) / (12 * blocks))
    )
    return ranks.assign(critical_difference=cd, alpha=alpha, matched_blocks=blocks)


def critical_difference_figure(frame, title):
    """Draw the rank axis, CD ruler and maximal contiguous non-separated groups."""
    import plotly.graph_objects as go

    data = frame.sort_values("mean_rank").reset_index(drop=True)
    ranks = data.mean_rank.to_numpy()
    cd = float(data.critical_difference.iloc[0])
    fig = go.Figure()
    fig.add_scatter(
        x=ranks,
        y=list(range(len(data))),
        text=data.classifier,
        mode="markers+text",
        textposition="middle right",
        name="Mean ranks",
    )
    fig.add_scatter(
        x=[1, 1 + cd], y=[-1, -1], mode="lines+markers", name=f"CD = {cd:.3f}"
    )
    level = len(data)
    for i, first in enumerate(ranks):
        j = i
        while j + 1 < len(ranks) and ranks[j + 1] - first <= cd:
            j += 1
        if j > i and (i == 0 or ranks[j] - ranks[i - 1] > cd):
            fig.add_scatter(
                x=[first, ranks[j]],
                y=[level, level],
                mode="lines",
                line=dict(width=5),
                showlegend=False,
                hovertext="Not separated by Nemenyi CD (not equivalence)",
            )
            level += 1
    fig.update_layout(
        title=title,
        xaxis_title="Mean rank (lower is better)",
        yaxis=dict(visible=False),
        height=max(400, 35 * (level + 3)),
        xaxis=dict(range=[0.75, max(len(data) + 0.75, 1 + cd + 0.25)]),
    )
    return fig
