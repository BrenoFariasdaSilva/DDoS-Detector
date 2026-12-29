"""Mandatory standalone regression checks for optional Plotly figures.

Run in the dashboard environment, not the scientific training environment.
Missing rendering dependencies must fail this command, not skip its checks.
"""


def check_critical_difference():
    """Verify numerical ranks, CD ruler and non-separated groups in the figure."""
    import math

    import pandas as pd

    from Dashboards.research.critical_difference import (
        critical_difference_figure,
        critical_difference_table,
    )

    ranks = pd.DataFrame({"classifier": ["C", "A", "B"], "mean_rank": [3.0, 1.0, 2.0]})
    table = critical_difference_table(ranks, 10)
    figure = critical_difference_figure(table, "Critical difference regression")
    assert len(figure.data) == 4
    assert list(figure.data[0].text) == ["A", "B", "C"]
    assert list(figure.data[0].x) == [1.0, 2.0, 3.0]
    assert math.isclose(figure.data[1].x[1] - 1, table.critical_difference.iloc[0])
    assert [list(trace.x) for trace in figure.data[2:]] == [[1.0, 2.0], [2.0, 3.0]]
    return figure


def check_parallel():
    """Verify real Plotly coordinate dimensions, category labels and score range."""
    import pandas as pd

    from Dashboards.research.parallel import parallel_figure

    frame = pd.DataFrame(
        {
            "param: model": ['"a"', '"b"', '"a"', '"b"'],
            "param: depth": ["2", "2", "3", "3"],
            "f1_score": [0.4, 0.6, 0.5, 0.7],
        }
    )
    figure = parallel_figure(frame, "Parallel coordinates regression")
    trace = figure.data[0]
    assert trace.type == "parcoords"
    assert len(trace.dimensions) == 3
    assert list(trace.dimensions[0].ticktext) == ['"a"', '"b"']
    assert list(trace.dimensions[0].values) == [0, 1, 0, 1]
    assert list(trace.dimensions[2].values) == [0.4, 0.6, 0.5, 0.7]
    assert list(trace.dimensions[2].range) == [0, 1]
    assert trace.line.cmin == 0 and trace.line.cmax == 1
    return figure


def check_scientific_panels() -> None:
    """Keep direction, missing cells and eligibility gates visible."""
    from Dashboards.research.ablation_charts import panel

    effects = dict(metric="accuracy", grade="A", site_effects={"a": {"improvement": 0.1}, "b": {"improvement": -0.2}})
    chart = panel("CD01_Component_Contributions", [effects, dict(effects, grade="B"), dict(effects, site_effects={})])
    assert chart and list(chart[1].to_plotly_json()["data"][0]["z"]) == [[0.1, -0.2], [None, None]]
    assert panel("CD14_Meta_Analysis", [dict(status="ineligible")]) is None


def main():
    check_scientific_panels()
    check_critical_difference()
    check_parallel()
    print("Critical-difference and parallel-coordinate figure regressions passed.")


if __name__ == "__main__":
    main()
