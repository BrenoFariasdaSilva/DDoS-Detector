"""A failed RFE result export must remain an unfinished operation."""

import pytest


def test_rfe_csv_write_failure_is_not_reported_as_completed(tmp_path, monkeypatch):
    import rfe

    csv_output = tmp_path / 'results.csv'
    monkeypatch.setattr(rfe, 'get_results_csv_columns', lambda config: ['feature_name', 'hardware'])
    monkeypatch.setattr(rfe, 'build_result_row', lambda *args: {'feature_name': 'a'})
    monkeypatch.setattr(rfe, 'resolve_results_export_path', lambda path: (str(tmp_path), str(csv_output)))
    monkeypatch.setattr(rfe, 'populate_hardware_column_and_order', lambda frame, *args, **kwargs: frame)
    monkeypatch.setattr(rfe, 'load_and_merge_results_csv', lambda path, frame, columns: frame)
    monkeypatch.setattr(rfe, 'send_exception_via_telegram', lambda *args: None)
    monkeypatch.setattr(
        rfe,
        'generate_csv_and_image',
        lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError('synthetic RFE CSV OOM')),
    )
    with pytest.raises(MemoryError, match='synthetic RFE CSV OOM'):
        rfe.save_rfe_results('input.csv', [{'feature_name': 'a'}])
    assert not csv_output.exists()
