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

    ranks = pd.DataFrame({"classifier": ["C", "A", "B"], "mean_rank": [3., 1., 2.]})
    table = critical_difference_table(ranks, 10)
    figure = critical_difference_figure(table, "Critical difference regression")
    assert len(figure.data) == 4
    assert list(figure.data[0].text) == ["A", "B", "C"]
    assert list(figure.data[0].x) == [1., 2., 3.]
    assert math.isclose(figure.data[1].x[1] - 1, table.critical_difference.iloc[0])
    assert [list(trace.x) for trace in figure.data[2:]] == [[1., 2.], [2., 3.]]
    return figure


def main():
    check_critical_difference()
    print("Critical-difference figure regression passed.")


if __name__ == "__main__":
    main()
