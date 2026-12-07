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
    assert report.render_frame(frame, output.with_suffix(".csv"), lambda x: x, export, beside_csv=True) == str(output)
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


def test_optional_render_propagates_allocation_failure():
    warn = Mock()
    with pytest.raises(MemoryError, match='image allocation'):
        report.maybe_render([1], True, Mock(side_effect=MemoryError('image allocation')), warn)
    warn.assert_not_called()


@pytest.mark.parametrize('options', [{}, {'encoding': 'utf-8', 'quoting': 1}])
@pytest.mark.parametrize('rows', [0, 2, 100, 101])
def test_shared_csv_and_image_preserve_exact_serialization(tmp_path, options, rows):
    frame = pd.DataFrame({'a': ['a,b'] * rows, 'b': list(range(rows))})
    path = tmp_path / 'nested' / 'actual.csv'
    reference = tmp_path / 'expected.csv'
    frame.to_csv(str(reference), index=False, **options)
    render = Mock(side_effect=RuntimeError('renderer unavailable'))
    warn = Mock()
    report.write_csv_with_optional_image(frame, path, True, render, warn, **options)
    assert path.read_bytes() == reference.read_bytes()
    assert render.call_count == warn.call_count == int(rows <= 100)
    if rows <= 100:
        assert render.call_args.args[0] is frame
        assert render.call_args.args[1] == path.with_suffix('.png')
        assert warn.call_args.args[0] == path
        assert str(warn.call_args.args[1]) == 'renderer unavailable'


def test_shared_csv_failure_never_invokes_renderer(tmp_path):
    frame = Mock()
    frame.to_csv.side_effect = OSError('write failure')
    render, warn = Mock(), Mock()
    with pytest.raises(OSError, match='write failure'):
        report.write_csv_with_optional_image(frame, tmp_path / 'x.csv', True, render, warn)
    render.assert_not_called()
    warn.assert_not_called()


def test_failed_csv_export_preserves_previous_result(tmp_path):
    path = tmp_path / 'result.csv'
    path.write_text('old\n')
    frame = Mock()

    def fail(staged, **_options):
        from pathlib import Path

        Path(staged).write_text('partial')
        raise MemoryError('simulated export OOM')

    frame.to_csv.side_effect = fail
    with pytest.raises(MemoryError):
        report.write_csv_with_optional_image(frame, path, False, Mock(), Mock())
    assert path.read_text() == 'old\n'


def test_csv_validator_prevents_publication_after_source_changes(tmp_path):
    path = tmp_path / 'result.csv'
    path.write_text('old\n')
    source = tmp_path / 'source.csv'
    source.write_text('original\n')
    frame = Mock()

    def write_then_change(staged, **_options):
        from pathlib import Path

        Path(staged).write_text('new\n')
        source.write_text('changed\n')

    def validate(_staged):
        if source.read_text() != 'original\n':
            raise RuntimeError('source changed')

    frame.to_csv.side_effect = write_then_change
    with pytest.raises(RuntimeError, match='source changed'):
        report.write_csv_with_optional_image(frame, path, False, Mock(), Mock(), validator=validate)
    assert path.read_text() == 'old\n'
