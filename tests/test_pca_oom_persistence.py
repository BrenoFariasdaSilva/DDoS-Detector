"""A failed PCA result export must remain an unfinished operation."""

import pytest
import pandas as pd
from types import SimpleNamespace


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


def test_pca_retry_reuses_verified_component_and_does_not_duplicate_report_rows(tmp_path, monkeypatch):
    import pca
    from utils.oom_artifact import completion_path
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV

    source = tmp_path / "input.csv"
    source.write_text("feature,label\n1,0\n2,1\n", encoding="utf-8")
    report = tmp_path / "results.csv"
    report.write_text("timestamp,n_components,hardware\nold,1,cpu\n", encoding="utf-8")
    config = {
        "export": {
            "results_dir": str(tmp_path),
            "results_filename": "results.csv",
            "results_csv_columns": ["timestamp", "n_components", "hardware"],
        }
    }
    monkeypatch.setattr(pca, "cfg", config, raising=False)
    monkeypatch.setattr(pca, "PCA_RECOVERY_IDENTITY", "known-run")
    monkeypatch.setattr(pca, "PCA_RECOVERY_DIR", str(tmp_path / ".oom_recovery"))
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT_SHA", pca.file_sha256(source))
    source_stat = source.stat()
    monkeypatch.setattr(
        pca, "PCA_RECOVERY_INPUT_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    monkeypatch.setattr(pca, "PCA_RECOVERY_CSV_PATH", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_RUN_FILE", None)
    monkeypatch.setattr(pca, "PCA_RECOVERY_RUN_TAG", "run-tag")
    monkeypatch.setattr(pca, "build_result_rows", lambda *_: [{"timestamp": "new", "n_components": 2}])
    monkeypatch.setattr(pca, "populate_hardware_column", lambda frame, **kwargs: frame.assign(hardware="cpu"))
    monkeypatch.setattr(pca, "generate_csv_and_image", lambda frame, path, **kwargs: frame.to_csv(path, index=False))
    monkeypatch.setattr(pca, "save_pca_model_artifacts", lambda *args: None)
    monkeypatch.setattr(pca, "send_exception_via_telegram", lambda *args: None)

    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "0")
    pca._pca_prepare_run_file()
    result = {"n_components": 2, "cv_f1_score": 0.8}
    pca._pca_save_checkpoint(result)
    pca.save_pca_results(str(source), [result], config)
    assert pd.read_csv(report).n_components.tolist() == [1, 2]

    monkeypatch.setattr(pca, "PCA_RECOVERY_RUN_TAG", "other-run")
    monkeypatch.setattr(pca, "build_result_rows", lambda *_: [{"timestamp": "new", "n_components": 3}])
    pca.save_pca_results(str(source), [{"n_components": 3}], config)
    monkeypatch.setattr(pca, "PCA_RECOVERY_RUN_TAG", "run-tag")
    monkeypatch.setattr(pca, "build_result_rows", lambda *_: [{"timestamp": "new", "n_components": 2}])
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    pca._pca_prepare_run_file()
    assert pca._pca_load_checkpoint(2) == result
    pca.save_pca_results(str(source), [result], config)
    assert sorted(pd.read_csv(report).n_components.tolist()) == [1, 2, 3]

    checkpoint = pca._pca_checkpoint(2)
    orphan = checkpoint.with_name(f".{checkpoint.stem}.abcdefgh{checkpoint.suffix}")
    orphan.write_bytes(b"partial")
    assert pca._pca_load_checkpoint(2) == result
    assert not orphan.exists()
    checkpoint.write_bytes(b"corrupt")
    assert pca._pca_load_checkpoint(2) is None
    completion_path(checkpoint).unlink()


@pytest.mark.parametrize("boot_recovery", [False, True])
def test_pca_retry_runs_only_unfinished_component(tmp_path, monkeypatch, boot_recovery):
    import pca
    from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
    from utils.oom_supervisor import SUPERVISED_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    config = {"export": {"results_dir": str(tmp_path), "results_filename": "results.csv"}}
    monkeypatch.setattr(pca, "cfg", config, raising=False)
    monkeypatch.setattr(pca, "SKIP_TRAIN_IF_MODEL_EXISTS", False)
    monkeypatch.setattr(pca, "CROSS_N_FOLDS", 2)
    monkeypatch.setattr(pca, "CPU_PROCESSES", 1)
    monkeypatch.setattr(pca, "N_JOBS", 1)
    monkeypatch.setattr(
        pca,
        "load_and_prepare_pca_dataset",
        lambda *_: (
            pd.DataFrame({"a": range(40), "b": range(40), "c": range(40)}),
            pd.Series([0, 1] * 20, name="label"),
        ),
    )
    monkeypatch.setattr(pca, "validate_and_filter_components", lambda values, count: values)
    monkeypatch.setattr(pca, "_evaluate_selected", lambda *_: None)
    monkeypatch.setattr(pca, "print_pca_configuration", lambda *_: None)
    monkeypatch.setattr(pca, "print_best_pca_configuration", lambda *_: None)
    saved = []
    monkeypatch.setattr(pca, "save_pca_results", lambda *args: saved.append(args[1]))
    monkeypatch.setattr(pca, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.delenv("DDOS_DETECTOR_BOOT_RUN_ID", raising=False)
    if boot_recovery:
        monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "test-pca-boot-run")
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    calls = []

    def evaluate(_train, _labels, _test, _test_labels, components, _scaler, _seed, **options):
        assert _test is None and _test_labels is None
        assert options == {"scale_data": True, "remove_zero_variance": True}
        calls.append(list(components))
        for component in components:
            if component == 3 and len(calls) == 1:
                raise MemoryError("simulated second component failure")
            pca._pca_save_checkpoint({"n_components": component, "cv_f1_score": 0.8, "feature_mask": [True] * 3})
        return [{"n_components": component, "cv_f1_score": 0.8, "feature_mask": [True] * 3} for component in components]

    monkeypatch.setattr(pca, "execute_pca_sequential", evaluate)
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "0")
    with pytest.raises(MemoryError):
        pca.run_pca_analysis(str(source), [2, 3], parallel=False)

    if boot_recovery:
        monkeypatch.setattr(pca.psutil, "Process", lambda *_: SimpleNamespace(create_time=lambda: 1234567890.0))
    monkeypatch.setenv(AUTO_RESTART_ATTEMPT_ENV, "1")
    pca.run_pca_analysis(str(source), [2, 3], parallel=False)
    assert calls == [[2, 3], [3]]
    assert [result["n_components"] for result in saved[0]] == [2, 3]

    source.write_text("a,b,label\n5,6,0\n7,8,1\n", encoding="utf-8")
    pca.run_pca_analysis(str(source), [2, 3], parallel=False)
    assert calls[-1] == [2, 3]


def test_pca_does_not_certify_data_changed_during_load(tmp_path, monkeypatch):
    import pca
    from utils.oom_supervisor import SUPERVISED_ENV

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n", encoding="utf-8")
    monkeypatch.setattr(pca, "SKIP_TRAIN_IF_MODEL_EXISTS", False)
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    monkeypatch.setattr(pca, "send_exception_via_telegram", lambda *args: None)

    def load_then_change(_path, _remove_zero_variance):
        source.write_text("a,b,label\n9,8,1\n", encoding="utf-8")
        return pd.DataFrame({"a": [1], "b": [2]}), [0]

    monkeypatch.setattr(pca, "load_and_prepare_pca_dataset", load_then_change)
    with pytest.raises(RuntimeError, match="changed while loading"):
        pca.run_pca_analysis(str(source), [1], parallel=False)


def test_pca_recovery_preserves_unreadable_historical_report(tmp_path, monkeypatch):
    import pca
    from utils.oom_supervisor import SUPERVISED_ENV

    report = tmp_path / "results.csv"
    report.write_bytes(b"not,a,valid,report\n\xff")
    monkeypatch.setenv(SUPERVISED_ENV, "1")
    monkeypatch.setattr(pca, "send_exception_via_telegram", lambda *args: None)
    before = report.read_bytes()
    with pytest.raises(UnicodeDecodeError):
        pca.merge_or_create_results_df(
            str(report), pd.DataFrame([{"timestamp": "new", "n_components": 2}]), ["timestamp", "n_components"]
        )
    assert report.read_bytes() == before


def test_pca_checkpoint_restores_fitted_estimators(tmp_path, monkeypatch):
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    import pca

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    source_stat = source.stat()
    monkeypatch.setattr(pca, "PCA_RECOVERY_IDENTITY", "fitted-run")
    monkeypatch.setattr(pca, "PCA_RECOVERY_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_CSV_PATH", str(source))
    monkeypatch.setattr(
        pca, "PCA_RECOVERY_INPUT_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    features = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    labels = np.array([0, 0, 1, 1])
    transformer = PCA(n_components=1).fit(features)
    model = RandomForestClassifier(n_estimators=2, random_state=7, n_jobs=1).fit(
        transformer.transform(features), labels
    )
    pca._pca_save_checkpoint({"n_components": 1, "pca_object": transformer, "trained_classifier": model})

    recovered = pca._pca_load_checkpoint(1)
    assert recovered is not None
    assert (
        recovered["trained_classifier"].predict(recovered["pca_object"].transform(features)).tolist()
        == model.predict(transformer.transform(features)).tolist()
    )


def test_pca_report_validator_preserves_old_csv_if_source_changes_during_write(tmp_path, monkeypatch):
    import pca
    from unittest.mock import Mock
    from pathlib import Path

    source = tmp_path / "input.csv"
    source.write_text("old input\n", encoding="utf-8")
    source_stat = source.stat()
    output = tmp_path / "results.csv"
    output.write_text("old result\n", encoding="utf-8")
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_CSV_PATH", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT_SHA", pca.file_sha256(source))
    monkeypatch.setattr(
        pca, "PCA_RECOVERY_INPUT_STAT", (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
    )
    monkeypatch.setattr(pca, "send_exception_via_telegram", lambda *args: None)
    frame = Mock()

    def write_then_change(staged, **_options):
        Path(staged).write_text("new result\n")
        source.write_text("changed input\n")

    frame.to_csv.side_effect = write_then_change
    with pytest.raises(RuntimeError, match="before result publication"):
        pca.generate_csv_and_image(frame, output, is_visualizable=False)
    assert output.read_text() == "old result\n"


def test_pca_boot_identity_preserves_input_and_legacy_owner_checks(tmp_path, monkeypatch):
    import pca

    source = tmp_path / "input.csv"
    source.write_text("a,b,label\n1,2,0\n3,4,1\n", encoding="utf-8")
    monkeypatch.setattr(pca, "cfg", {"seed": 7}, raising=False)
    monkeypatch.setattr(pca, "CROSS_N_FOLDS", 2)
    monkeypatch.setattr(pca, "CPU_PROCESSES", 1)
    monkeypatch.setattr(pca, "N_JOBS", 1)
    creation_time = [100.0]
    monkeypatch.setattr(pca.psutil, "Process", lambda *_: SimpleNamespace(create_time=lambda: creation_time[0]))

    def identity():
        return pca._pca_recovery_identity(str(source), [1, 2], False, 1, 7, True, True)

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
    monkeypatch.setattr(pca, "cfg", {"seed": 8}, raising=False)
    assert identity() != enrolled
    monkeypatch.setattr(pca, "cfg", {"seed": 7}, raising=False)
    source.write_text("a,b,label\n9,8,0\n7,6,1\n", encoding="utf-8")
    assert identity() != enrolled
