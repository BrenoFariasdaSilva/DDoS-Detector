"""A failed RFE result export must remain an unfinished operation."""

import pytest
import pandas as pd
from pathlib import Path
from types import SimpleNamespace
import numpy as np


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
    assert all(Path(path).is_file() for path in (model_path, scaler_path, features_path, params_path))

    for output in (model_path, scaler_path, features_path, params_path):
        path = Path(output)
        path.rename(tmp_path / f"Models{path.name}")
    recovered = rfe.load_exported_artifacts(str(source))
    assert recovered is not None
    assert recovered[2] == ["a"]


def test_rfe_retry_reuses_only_verified_folds(tmp_path, monkeypatch):
    import rfe
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    source_stat = source.stat()
    monkeypatch.setattr(rfe, "RFE_RECOVERY_IDENTITY", "fold-run")
    monkeypatch.setattr(rfe, "RFE_RECOVERY_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE", str(source))
    monkeypatch.setattr(
        rfe, "RFE_RECOVERY_SOURCE_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    monkeypatch.setattr(rfe, "send_telegram_message", lambda *args: None)
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(rfe.runtime_progress, "emit_progress_record", lambda *args: None)
    calls = []

    def selector(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError("second fold allocation failed")
        return SimpleNamespace(ranking_=np.array([1, 2]), support_=np.array([True, False])), None, 0.5

    monkeypatch.setattr(rfe, "run_rfe_selector", selector)
    monkeypatch.setattr(rfe, "compute_rfe_metrics", lambda *args, **kwargs: (0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 1.0, 0.1))
    features = np.arange(16, dtype=float).reshape(8, 2)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "0")
    with pytest.raises(MemoryError):
        rfe.run_cv_fold_loop(features, labels, 2, 1, 1, "random_forest", 7, str(source), 0.2)

    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    metrics, rankings, supports, training, extraction = rfe.run_cv_fold_loop(
        features, labels, 2, 1, 1, "random_forest", 7, str(source), 0.2
    )
    assert len(calls) == 3
    assert len(metrics) == len(rankings) == len(supports) == 2
    assert training == 2.0
    assert extraction == pytest.approx(1.2)

    fold = rfe._rfe_fold_path(1)
    fold.write_bytes(b"corrupt")
    assert rfe._rfe_load_fold(1, 2, 2) is None


def test_rfe_retry_replaces_own_report_row_and_preserves_other_runs(tmp_path, monkeypatch):
    import rfe

    source = tmp_path / "input.csv"
    source.write_text("a,label\n1,0\n", encoding="utf-8")
    report = tmp_path / "results.csv"
    report.write_text("timestamp,n_features,hardware\nold,1,cpu\n", encoding="utf-8")
    monkeypatch.setattr(rfe, "RFE_RECOVERY_RUN_TAG", "first-run")
    monkeypatch.setattr(rfe, "get_results_csv_columns", lambda *_: ["timestamp", "n_features", "hardware"])
    monkeypatch.setattr(
        rfe, "build_result_row", lambda result, *_: {"timestamp": "new", "n_features": result["n_features"]}
    )
    monkeypatch.setattr(rfe, "resolve_results_export_path", lambda *_: (str(tmp_path), str(report)))
    monkeypatch.setattr(
        rfe, "populate_hardware_column_and_order", lambda frame, *args, **kwargs: frame.assign(hardware="cpu")
    )
    monkeypatch.setattr(rfe, "generate_csv_and_image", lambda frame, path, **kwargs: frame.to_csv(path, index=False))
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)

    rfe.save_rfe_results(str(source), {"n_features": 2})
    monkeypatch.setattr(rfe, "RFE_RECOVERY_RUN_TAG", "other-run")
    rfe.save_rfe_results(str(source), {"n_features": 3})
    monkeypatch.setattr(rfe, "RFE_RECOVERY_RUN_TAG", "first-run")
    rfe.save_rfe_results(str(source), {"n_features": 2})
    assert sorted(pd.read_csv(report).n_features.tolist()) == [1, 2, 3]


def test_rfe_retry_loads_only_verified_model_bundle(tmp_path, monkeypatch):
    import rfe
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    source_stat = source.stat()
    monkeypatch.setattr(rfe, "RFE_RECOVERY_IDENTITY", "verified-model")
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE", str(source))
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE_SHA", rfe.file_sha256(source))
    monkeypatch.setattr(
        rfe, "RFE_RECOVERY_SOURCE_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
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
    exported = rfe.export_final_model(features, features.columns, ["a"], [0, 0, 1, 1], str(source))
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    monkeypatch.setattr(rfe, "export_final_model", lambda *args: pytest.fail("verified model was retrained"))
    recovered = rfe.get_final_model(str(source), features, [0, 0, 1, 1], ["a"], features.columns)
    assert recovered[2] == ["a"]
    assert rfe._rfe_load_verified_model(str(source), ["b"]) is None
    Path(exported[4]).write_bytes(b"corrupt")
    assert rfe._rfe_load_verified_model(str(source), ["a"]) is None


def test_rfe_does_not_certify_data_changed_during_load(tmp_path, monkeypatch):
    import rfe
    from utils.oom_supervisor import SUPERVISED_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,label\n1,0\n2,1\n", encoding="utf-8")
    config = rfe.get_default_config()
    config["rfe"]["export"]["results_dir"] = str(tmp_path)
    monkeypatch.setattr(rfe, "CONFIG", config)
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)

    def load_then_change(_path):
        source.write_text("a,label\n9,0\n8,1\n", encoding="utf-8")
        return pd.DataFrame({"a": [1, 2], "label": [0, 1]})

    monkeypatch.setattr(rfe, "load_dataset", load_then_change)
    monkeypatch.setattr(rfe, "preprocess_dataframe", lambda frame: frame)
    with pytest.raises(RuntimeError, match="changed while loading"):
        rfe.run_rfe(str(source))


def test_rfe_recovery_preserves_unreadable_historical_report(tmp_path, monkeypatch):
    import rfe
    from utils.oom_supervisor import SUPERVISED_ENV

    report = tmp_path / "results.csv"
    report.write_bytes(b"timestamp,n_features\n\xff")
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
    before = report.read_bytes()
    with pytest.raises(UnicodeDecodeError):
        rfe.load_and_merge_results_csv(
            str(report), pd.DataFrame([{"timestamp": "new", "n_features": 2}]), ["timestamp", "n_features"]
        )
    assert report.read_bytes() == before


def test_rfe_fold_metadata_uses_one_file_for_same_recovery_run(tmp_path):
    from utils.rfe_dashboard import publish_fold_observations

    report = tmp_path / "results.csv"
    for _ in range(2):
        assert publish_fold_observations(
            report, ["a"], [(0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 1.0, 0.1)], [[1]], [[1]], 7, 1, 0.2, event_id="a" * 32
        )
    assert len(list(tmp_path.glob("*.rfe_folds_meta.json"))) == 1


def test_rfe_report_validator_preserves_old_csv_if_source_changes_during_write(tmp_path, monkeypatch):
    import rfe
    from unittest.mock import Mock

    source = tmp_path / "input.csv"
    source.write_text("old input\n", encoding="utf-8")
    source_stat = source.stat()
    output = tmp_path / "results.csv"
    output.write_text("old result\n", encoding="utf-8")
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE", str(source))
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE_SHA", rfe.file_sha256(source))
    monkeypatch.setattr(
        rfe, "RFE_RECOVERY_SOURCE_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    frame = Mock()

    def write_then_change(staged, **_options):
        Path(staged).write_text("new result\n")
        source.write_text("changed input\n")

    frame.to_csv.side_effect = write_then_change
    with pytest.raises(RuntimeError, match="during evaluation"):
        rfe.generate_csv_and_image(frame, output, is_visualizable=False)
    assert output.read_text() == "old result\n"


def test_rfe_explicit_existing_model_is_snapshotted_for_retry(tmp_path, monkeypatch):
    import rfe
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    source_stat = source.stat()
    config = {
        "rfe": {
            "execution": {"skip_train_if_model_exists": True},
            "export": {"results_dir": str(tmp_path)},
            "model": {"random_state": 7},
            "multiprocessing": {"n_jobs": 1},
        }
    }
    monkeypatch.setattr(rfe, "CONFIG", config)
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0]})
    labels = [0, 0, 1, 1]
    rfe.export_final_model(features, features.columns, ["a"], labels, str(source))
    monkeypatch.setattr(rfe, "RFE_RECOVERY_IDENTITY", "legacy-copy")
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE", str(source))
    monkeypatch.setattr(rfe, "RFE_RECOVERY_SOURCE_SHA", rfe.file_sha256(source))
    monkeypatch.setattr(
        rfe, "RFE_RECOVERY_SOURCE_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "0")
    first = rfe.get_final_model(str(source), features, labels, ["b"], features.columns)
    assert first[2] == ["a"]  # The explicit historical model's selected features are retained.
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    monkeypatch.setattr(rfe, "load_exported_artifacts", lambda *_: pytest.fail("historical lookup repeated"))
    monkeypatch.setattr(rfe, "export_final_model", lambda *_: pytest.fail("model retrained"))
    second = rfe.get_final_model(str(source), features, labels, ["b"], features.columns)
    assert second[2] == ["a"]
    assert (
        second[0].predict(second[1].transform(features.values)[:, :1]).tolist()
        == first[0].predict(first[1].transform(features.values)[:, :1]).tolist()
    )


@pytest.mark.parametrize("boot_recovery", [False, True])
def test_real_rfe_cv_retry_reuses_folds_and_model_without_duplicate_row(tmp_path, monkeypatch, boot_recovery):
    import rfe

    notices = []
    monkeypatch.setattr(rfe, "record_validated_recovery", lambda *args: notices.append(args))
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
    from utils.oom_supervisor import SUPERVISED_ENV

    source = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "a": [float(index) for index in range(24)],
            "b": [float(index % 5) for index in range(24)],
            "c": [float(index % 3) for index in range(24)],
            "label": [0] * 12 + [1] * 12,
        }
    ).to_csv(source, index=False)
    config = rfe.get_default_config()
    config["rfe"]["export"]["results_dir"] = str(tmp_path)
    config["rfe"]["selection"]["n_features_to_select"] = 1
    config["rfe"]["cross_validation"]["n_folds"] = 2
    config["rfe"]["multiprocessing"]["n_jobs"] = 1
    monkeypatch.setattr(rfe, "CONFIG", config)
    monkeypatch.setattr(rfe, "send_telegram_message", lambda *args: None)
    monkeypatch.setattr(rfe, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(rfe.runtime_progress, "emit_progress_record", lambda *args: None)
    monkeypatch.setattr(rfe, "generate_csv_and_image", lambda frame, path, **kwargs: frame.to_csv(path, index=False))
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "0")
    monkeypatch.delenv("DDOS_DETECTOR_BOOT_RUN_ID", raising=False)
    if boot_recovery:
        monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "test-rfe-boot-run")
    original_selector = rfe.run_rfe_selector
    selection_calls = []

    def fail_second_fold(*args, **kwargs):
        selection_calls.append(1)
        if len(selection_calls) == 2:
            raise MemoryError("simulated RFE fold allocation failure")
        return original_selector(*args, **kwargs)

    monkeypatch.setattr(rfe, "run_rfe_selector", fail_second_fold)
    with pytest.raises(MemoryError, match="simulated RFE fold"):
        rfe.run_rfe(str(source))

    report = rfe.selection_evidence.training_directory(tmp_path, source) / "RFE_Results.csv"
    assert not report.exists()
    if boot_recovery:
        monkeypatch.setattr(rfe.psutil, "Process", lambda *_: SimpleNamespace(create_time=lambda: 1234567890.0))
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    monkeypatch.setattr(rfe, "run_rfe_selector", original_selector)
    rfe.run_rfe(str(source))
    assert report.is_file()
    assert len(notices) == 1
    assert "fold 1/2" in notices[0][1]
    assert len(pd.read_csv(report)) == 1
    if boot_recovery:
        monkeypatch.setattr(rfe.psutil, "Process", lambda *_: SimpleNamespace(create_time=lambda: 1234567999.0))
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "2")
    monkeypatch.setattr(rfe, "run_rfe_selector", lambda *args, **kwargs: pytest.fail("completed fold refitted"))
    monkeypatch.setattr(rfe, "export_final_model", lambda *args, **kwargs: pytest.fail("final model refitted"))
    rfe.run_rfe(str(source))
    assert len(pd.read_csv(report)) == 1
    assert sum("fold" in progress for _, progress in notices) == 3
    assert sum("final-model" in progress for _, progress in notices) == 1


def test_rfe_boot_identity_preserves_input_and_legacy_owner_checks(tmp_path, monkeypatch):
    import rfe

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    monkeypatch.setattr(rfe, "CONFIG", {"seed": 7})
    creation_time = [100.0]
    monkeypatch.setattr(rfe.psutil, "Process", lambda *_: SimpleNamespace(create_time=lambda: creation_time[0]))

    def identity():
        return rfe._rfe_recovery_identity(source, rfe.file_sha256(source), 1, 1, "random_forest", 7)

    monkeypatch.delenv("DDOS_DETECTOR_BOOT_RUN_ID", raising=False)
    legacy = identity()
    creation_time[0] = 200.0
    assert identity() != legacy
    monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "first-boot-run")
    enrolled = identity()
    creation_time[0] = 300.0
    assert identity() == enrolled
    monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "second-boot-run")
    assert identity() != enrolled
    monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "first-boot-run")
    monkeypatch.setattr(rfe, "CONFIG", {"seed": 8})
    assert identity() != enrolled
    monkeypatch.setattr(rfe, "CONFIG", {"seed": 7})
    source.write_text("a,b,label\n9,8,0\n7,6,1\n", encoding="utf-8")
    assert identity() != enrolled
