"""Exercise target identity across configuration, preparation, fit and recovery."""

import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

import stacking
from utils.stacking import automl_pipeline, canonical_cache
from utils.stacking.target_resolution import Target, resolve_target


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Keep controlled failures and progress local."""
    for name in ("send_exception_via_telegram", "send_telegram_message", "log_training_phase"):
        monkeypatch.setattr(stacking, name, lambda *a, **kw: None)


def settings(monkeypatch, yaml_name=None, *args):
    """Merge the production parser with a selected configuration."""
    monkeypatch.setattr(sys, "argv", ["stacking.py", *args])
    return stacking.merge_configs(
        stacking.get_default_config(), {"dataset": {"target_column": yaml_name}}, stacking.parse_cli_args()
    )


def sensors():
    """Construct ordered, distinguishable columns with balanced labels."""
    return pd.DataFrame(
        {"temperature": range(40), "vibration": np.arange(40) ** 2 % 11, "target": ["idle", "active"] * 20}
    )


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("kind", ["numeric", "text", "categorical"])
def test_fit_preserves_exact_sensor_values_and_order(position, kind, monkeypatch):
    config = settings(monkeypatch, "missing", "--target-column", "target")
    frame = sensors()
    labels = frame.pop("target")
    if kind == "numeric":
        labels = (labels == "idle").astype(int)
    elif kind == "categorical":
        labels = labels.astype("category")
    frame.insert(position, "target", labels)
    frame["notes"] = "sensor"
    original = frame.copy()
    expected = stacking.scale_and_split(frame[["temperature", "vibration"]], labels, config=config)
    prepared = stacking.prepare_automl_training_data(frame, config)
    regular = stacking.prepare_evaluation_data_splits(frame, config)
    for arrays in (prepared, regular):
        for actual, reference in zip(arrays[:4], expected[:4], strict=True):
            np.testing.assert_array_equal(actual, reference)
    train, test, y, truth, _ = prepared
    model = DecisionTreeClassifier(random_state=42)
    stacking.evaluate_automl_model_on_test(model, "Decision Tree", train, y, test, truth, config=config)
    assert model.n_features_in_ == 2
    pd.testing.assert_frame_equal(frame, original)


def test_generic_predictor_and_resolution_log(monkeypatch, capsys):
    frame = sensors().rename(columns={"temperature": "y"})
    config = settings(monkeypatch)
    assert stacking.prepare_automl_training_data(frame, config)[0].shape == (32, 2)
    assert "target='target' method=detected fallback=False" in capsys.readouterr().out
    frame.rename(columns={"target": "state"}, inplace=True)
    assert resolve_target(frame, config).column == "state"
    assert "method=fallback fallback=True" in capsys.readouterr().out
    assert resolve_target(frame, settings(monkeypatch, "state")).method == "YAML"
    assert resolve_target(frame, settings(monkeypatch, "y", "--target-column", "state")).method == "CLI"


def test_ambiguous_and_missing_targets_fail_before_fit(monkeypatch):
    frame = sensors()
    frame["other"] = range(40)
    for data in (frame, frame.rename(columns={"other": "label"})):
        with pytest.raises(ValueError, match="Ambiguous.*--target-column"):
            stacking.preprocess_dataframe(data.copy(), config=settings(monkeypatch))
    with pytest.raises(ValueError, match="missing"):
        stacking.prepare_automl_training_data(frame, settings(monkeypatch, "unknown"))
    with pytest.raises(ValueError, match="unique"):
        stacking.prepare_automl_training_data(frame.rename(columns={"other": "target"}))
    with pytest.raises(ValueError, match="numeric predictor"):
        stacking.prepare_automl_training_data(frame[["target"]])
    frame.loc[0, "target"] = None
    with pytest.raises(ValueError, match="missing labels"):
        stacking.prepare_automl_training_data(frame, settings(monkeypatch, "target"))


def test_single_predictor_and_constant_target(monkeypatch):
    config = settings(monkeypatch)
    frame = sensors()[["temperature", "target"]]
    assert stacking.prepare_automl_training_data(frame, config)[0].shape == (32, 1)
    frame["target"] = 1
    cleaned = stacking.preprocess_dataframe(frame, config=config)
    assert list(cleaned) == ["temperature", "target"]
    assert stacking.prepare_automl_training_data(cleaned, config) is None


def test_target_paths_and_combined_handoff(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    sensors().to_csv(source, index=False)
    base = settings(monkeypatch)
    explicit = settings(monkeypatch, "target")
    cli = settings(monkeypatch, None, "--target-column", "target")
    other = settings(monkeypatch, "temperature")

    def path(config):
        return canonical_cache.cache_path(str(source), config, stacking, experiment_run=1)

    assert path(base) == path(stacking.get_default_config())
    assert path(explicit) == path(cli)
    assert len({path(base), path(explicit), path(other)}) == 3
    frame = sensors().rename(columns={"target": "attack_type"})
    frame.attrs["combined_inputs"] = (str(source),)
    with pytest.raises(ValueError, match="missing"):
        resolve_target(frame, explicit)
    frame.attrs["classification_source"] = Target("target", "source")
    assert resolve_target(frame, explicit).column == "attack_type"
    names = ["temperature", "vibration"]
    directory = automl_pipeline._artifact_directory(str(source), "target", names, base, stacking)
    assert directory != automl_pipeline._artifact_directory(str(source), "target", names[::-1], base, stacking)
    assert not (tmp_path / "Feature_Analysis").exists()


@pytest.mark.parametrize("invalid", ["", " ", 0, False, ["target"]])
def test_invalid_target_configuration(monkeypatch, invalid):
    with pytest.raises(ValueError, match="dataset.target_column"):
        settings(monkeypatch, invalid)


def test_file_to_fit_and_export(tmp_path, monkeypatch):
    """Check a nonfinal label through the file loader, estimator and export boundaries."""
    source = tmp_path / "input.csv"
    sensors()[["target", "temperature", "vibration"]].to_csv(source, index=False)
    config = settings(monkeypatch, "target")
    monkeypatch.setattr(stacking, "CONFIG", config)
    frame, names = stacking.load_and_preprocess_dataset(str(source), None, config)
    assert names == ["temperature", "vibration"]
    assert list(frame) == [*names, "target"]
    model = DecisionTreeClassifier(random_state=42)
    monkeypatch.setattr(stacking, "run_automl_model_search", lambda *a: ("Decision Tree", {}, None))
    monkeypatch.setattr(stacking, "create_model_from_params", lambda *a: model)
    monkeypatch.setattr(stacking, "run_automl_stacking_phase", lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(stacking, "export_automl_search_history", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "add_hardware_column", lambda df, cols: df)
    monkeypatch.setattr(stacking, "generate_csv_and_image", lambda df, path, **kw: df.to_csv(path, index=False))
    old = tmp_path / "Feature_Analysis" / "AutoML" / "AutoML_Results.csv"
    old.parent.mkdir(parents=True)
    old.write_text("historical")
    stacking.run_automl_pipeline(str(source), frame, ["stale"], config=config)
    assert model.n_features_in_ == 2
    assert old.read_text() == "historical"
    directory = automl_pipeline._artifact_directory(str(source), "target", names, config, stacking)
    (attempt,) = directory.glob("attempt-*")
    results = pd.read_csv(attempt / "AutoML_Results.csv")
    assert results["n_features"].tolist() == [2]
    assert results["top_features"].tolist() == ['["temperature", "vibration"]']


@pytest.mark.parametrize("suffix,separator", [("csv", ","), ("txt", "\t")])
@pytest.mark.parametrize("prefix", ["", "   \n", "\n   \r\n"])
def test_duplicate_headers_rejected_before_pandas(tmp_path, suffix, separator, prefix):
    source = tmp_path / f"signals.{suffix}"
    source.write_text(prefix + separator.join(["temp", "target", "target"]) + "\n")
    with pytest.raises(ValueError, match="unique column names"):
        stacking.dispatch_format_loader(str(source), suffix, config=stacking.get_default_config())


def test_duplicate_header_recovery(tmp_path):
    from utils.stacking.cache_recovery import _population

    source = tmp_path / "duplicate.csv"
    source.write_text("    \ntemperature,target,target\n")
    with pytest.raises(ValueError, match="unique column names"):
        _population(str(source), [], "separate_files", stacking, {"dataset": {"target_column": "target"}})


def test_empty_source_and_substring_conflicts(monkeypatch):
    with pytest.raises(ValueError, match="missing"):
        stacking.preprocess_dataframe(sensors().iloc[:0], config=settings(monkeypatch, "absent"))
    frame = sensors().rename(columns={"temperature": "attack_label", "target": "speed"})
    with pytest.raises(ValueError, match="--target-column"):
        resolve_target(frame, {})


def test_programmatic_overrides_and_recovery(monkeypatch):
    captured = []
    monkeypatch.setattr(stacking, "initialize_config", lambda **kw: settings(monkeypatch, "initial"))
    monkeypatch.setattr(stacking, "initialize_logger", lambda **kw: None)
    monkeypatch.setattr(stacking, "main", lambda config: captured.append(config))
    stacking.run_stacking_pipeline(dataset={"target_column": "state"}, stacking={"results_dir": "reports"})
    actual = captured[0]
    expected = settings(monkeypatch, "state", "--stacking-results-dir", "reports")
    assert actual["stacking"]["results_dir"] == expected["stacking"]["results_dir"]
    assert stacking.build_experiment_run_config(actual, 2)["dataset"]["target_column"] == "state"


def test_combined_legacy_y_requires_explicit_identity(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    sensors().rename(columns={"temperature": "y"}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Historical combined detection"):
        stacking.process_single_file(str(source), settings(monkeypatch))
    _, target, names = stacking.process_single_file(str(source), settings(monkeypatch, "target"))
    assert target == "target"
    assert names == ["y", "vibration"]


def test_make_target_argument_boundaries(tmp_path, monkeypatch):
    """Intercept both service preparation and execution before any real setup."""
    import json
    from pathlib import Path
    import subprocess

    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    recorder = tmp_path / "record"
    recorder.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "if 'run-experiment' in sys.argv:\n"
        "    with open('args.json', 'w') as f: json.dump(sys.argv[4:], f)\n"
    )
    recorder.chmod(0o700)
    for target in ("stacking", "stacking-full"):
        subprocess.run(
            [
                "make",
                "-f",
                str(makefile),
                "-o",
                "experiment-dependencies",
                target,
                f"PYTHON={recorder}",
                "CLEAR_CMD=:",
                'ARGS=--target-column "Sensor State" --config "demo file.yaml"',
            ],
            cwd=tmp_path,
            check=True,
            timeout=10,
        )
        args = json.loads((tmp_path / "args.json").read_text())
        assert args[-4:] == ["--target-column", "Sensor State", "--config", "demo file.yaml"]
        assert settings(monkeypatch, "unused", *args[1:])["dataset"]["target_column"] == "Sensor State"


def test_conflicting_options_and_unknown_key(monkeypatch):
    with pytest.raises(SystemExit):
        settings(monkeypatch, None, "--target-column", "a", "--target-column", "b")
    same = settings(monkeypatch, None, "--target-column", "a", "--target-column", "a")
    assert same["dataset"]["target_column"] == "a"
    with pytest.raises(ValueError, match="dataset.target_column"):
        stacking.merge_configs(stacking.get_default_config(), {"dataset": {"target_col": "typo"}}, None)


@pytest.mark.parametrize("name", ["../a.csv", "results", "model_search_search_history.csv", "AutoML_best_model.joblib"])
def test_result_file_collisions(name):
    with pytest.raises(ValueError, match="results_filename"):
        automl_pipeline._results_filename({"automl": {"results_filename": name}})
