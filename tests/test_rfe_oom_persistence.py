"""A failed RFE result export must remain an unfinished operation."""

import pytest
import pandas as pd
from pathlib import Path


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


def test_rfe_model_exports_are_discoverable_in_models_directory(tmp_path, monkeypatch):
    import rfe

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    monkeypatch.setattr(
        rfe,
        "CONFIG",
        {
            "rfe": {
                "export": {"results_dir": str(tmp_path)},
                "model": {"random_state": 7},
                "multiprocessing": {"n_jobs": 1},
            }
        },
    )
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0]})
    model, scaler, selected, model_path, scaler_path, features_path, _params, params_path = rfe.export_final_model(
        features, features.columns, ["a"], [0, 0, 1, 1], str(source)
    )
    models_dir = tmp_path / "Models"
    assert model_path.startswith(str(models_dir) + "/")
    assert scaler_path.startswith(str(models_dir) + "/")
    assert features_path.startswith(str(models_dir) + "/")
    assert params_path.startswith(str(models_dir) + "/")
    assert models_dir.is_dir()
    assert len(list(models_dir.iterdir())) == 4

    for output in (model_path, scaler_path, features_path, params_path):
        path = Path(output)
        path.rename(tmp_path / f"Models{path.name}")
    models_dir.rmdir()
    recovered = rfe.load_exported_artifacts(str(source))
    assert recovered is not None
    assert recovered[2] == ["a"]
