"""A failed PCA result export must remain an unfinished operation."""

import pytest


def test_pca_csv_write_failure_is_not_reported_as_completed(tmp_path, monkeypatch):
    import pca

    csv_output = tmp_path / 'results.csv'
    monkeypatch.setattr(pca, 'resolve_pca_output_dir', lambda *args: (str(tmp_path), str(csv_output)))
    monkeypatch.setattr(pca, 'build_result_rows', lambda *args: [{'n_components': 2}])
    monkeypatch.setattr(pca, 'populate_hardware_column', lambda frame, **kwargs: frame)
    monkeypatch.setattr(pca, 'merge_or_create_results_df', lambda path, frame, header: frame)
    monkeypatch.setattr(pca, 'send_exception_via_telegram', lambda *args: None)

    def fail_export(_frame, _path, **_options):
        raise MemoryError('simulated PCA CSV OOM')

    monkeypatch.setattr(pca, 'generate_csv_and_image', fail_export)
    monkeypatch.setattr(pca, 'save_pca_model_artifacts', lambda *args: pytest.fail('models saved after CSV failure'))
    with pytest.raises(MemoryError, match='simulated PCA CSV OOM'):
        pca.save_pca_results(
            'input.csv', [{'n_components': 2}], {'export': {'results_csv_columns': ['n_components', 'hardware']}}
        )
    assert not csv_output.exists()
