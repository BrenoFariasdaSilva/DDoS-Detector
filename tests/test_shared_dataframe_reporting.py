"""Regression tests for stripe orientation, export path and failure policy."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from utils import dataframe_reporting as report


def test_styles():
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=[2, 3])
    assert report.column_stripes(frame.iloc[1]) == ["background-color: #ffffff", "background-color: #f2f2f2"]
    assert report.row_stripes(frame.iloc[1]) == ["background-color: #f2f2f2;"] * 2
    for stripe, bordered in [(report.column_stripes, False), (report.row_stripes, True)]:
        styled = report.style_frame(frame, stripe, bordered=bordered)
        expected = frame.style.apply(stripe, axis=1)
        if bordered:
            expected = expected.set_table_attributes('style="border-collapse:collapse; width:100%;"')
            expected = expected.set_properties(border="1px solid #ddd", padding="6px")
        assert styled.set_uuid("stable").to_html() == expected.set_uuid("stable").to_html()


def test_output_paths(tmp_path):
    output = tmp_path / "sub dir" / "x.png"
    fs = SimpleNamespace(access=Mock(return_value=False), W_OK=2)
    with pytest.raises(PermissionError, match="Directory not writable"):
        report.prepare_output_path(output, check_writable=True, filesystem=fs)
    assert output.parent.is_dir()
    assert report.prepare_output_path(output) == output
    export = Mock()
    frame = object()
    assert report.render_frame(frame, output, lambda x: x, export) is None
    export.assert_called_once_with(frame, output)
    export.reset_mock()
    assert report.render_frame(frame, output.with_suffix(".csv"), lambda x: x, export,
                               beside_csv=True) == str(output)
    export.assert_called_once_with(frame, str(output))


@pytest.mark.parametrize("rows, enabled, count", [(0, True, 1), (100, True, 1), (101, True, 0), (5, False, 0)])
def test_optional_render(rows, enabled, count):
    failure = RuntimeError("PNG failed")
    render = Mock(side_effect=failure)
    warn = Mock()
    report.maybe_render([None] * rows, enabled, render, warn)
    assert render.call_count == warn.call_count == count
    if count:
        warn.assert_called_once_with(failure)
