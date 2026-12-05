"""Exercise actual Streamlit table widgets independently of scientific dependencies."""

from Dashboards.table_view import table_prefix
from Dashboards.smoke_check import app_test_context


def main() -> None:
    """Verify table query state, pagination, projection and per-table reset."""
    import atexit

    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.app_test import TMP_DIR

    # Streamlit owns this shared directory until all AppTest runs finish.
    atexit.register(TMP_DIR.cleanup)

    with app_test_context(__file__):
        app = AppTest.from_string("""import pandas as pd
from Dashboards.table_view import interactive_table
frame = pd.DataFrame({"model": ["RF" if i % 2 else "LR" for i in range(120)],
                      "score": [str(i) for i in range(120)],
                      "note": ["Needle" if i in (7, 59, 119) else "" for i in range(120)]})
interactive_table(frame, key="fixture", default_page_size=50)
interactive_table(frame.iloc[:2], key="independent", default_page_size=50)
""")
    columns = ["model", "score", "note"]
    first = table_prefix("fixture", columns)
    second = table_prefix("independent", columns)

    def displayed():
        assert not app.exception, str(app.exception)
        return app.dataframe[0].value

    app.run(timeout=60)
    assert displayed().score.tolist() == [str(i) for i in range(50)]
    app.number_input(key=first + "page").set_value(2).run(timeout=60)
    assert displayed().score.tolist() == [str(i) for i in range(50, 100)]
    app.selectbox(key=first + "sort").set_value("score").run(timeout=60)
    app.checkbox(key=first + "numeric").check().run(timeout=60)
    app.checkbox(key=first + "descending").check().run(timeout=60)
    assert displayed().score.tolist() == [str(i) for i in range(119, 69, -1)]
    app.text_input(key=first + "search").set_value("needle").run(timeout=60)
    assert displayed().score.tolist() == ["119", "59", "7"]
    app.multiselect(key=first + "filter-columns").set_value(["score"]).run(timeout=60)
    app.selectbox(key=first + "operator-1").set_value("numeric range").run(timeout=60)
    app.text_input(key=first + "minimum-1").set_value("50").run(timeout=60)
    app.multiselect(key=first + "visible").set_value(["score", "model"]).run(timeout=60)
    assert displayed().columns.tolist() == ["score", "model"]
    assert displayed().score.tolist() == ["119", "59"]
    app.text_input(key=second + "search").set_value("LR").run(timeout=60)
    assert app.dataframe[1].value.score.tolist() == ["0"]
    app.button(key=first + "reset").click().run(timeout=60)
    assert displayed().score.tolist() == [str(i) for i in range(50)]
    assert app.dataframe[1].value.score.tolist() == ["0"]
    print("Interactive table widget regressions passed.")


if __name__ == "__main__":
    main()
