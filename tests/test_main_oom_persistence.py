"""Main classifier results must not expose a partial CSV after allocation failure."""

import pandas as pd
import pytest


def test_main_preserves_prior_report_when_csv_export_fails(tmp_path, monkeypatch):
    import main

    report = tmp_path / 'report.csv'
    report.write_text('previous,complete\n1,2\n', encoding='utf-8')
    monkeypatch.setattr(main.run_metadata, 'annotate_hardware', lambda frame: frame)
    monkeypatch.setattr(main, 'send_exception_via_telegram', lambda *_args: None)

    def interrupted_export(_frame, path, **_kwargs):
        with open(path, 'w', encoding='utf-8') as stream:
            stream.write('partial,')
        raise MemoryError('simulated CSV allocation failure')

    monkeypatch.setattr(pd.DataFrame, 'to_csv', interrupted_export)
    with pytest.raises(MemoryError, match='simulated CSV allocation failure'):
        main.generate_csv_and_image(pd.DataFrame({'new': [1]}), str(report), is_visualizable=False)

    assert report.read_text(encoding='utf-8') == 'previous,complete\n1,2\n'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['report.csv']
