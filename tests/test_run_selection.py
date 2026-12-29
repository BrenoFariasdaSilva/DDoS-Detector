"""Check the Stacking selection contract from early launch through scientific configuration."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import stacking
from utils import boot_recovery
from utils.stacking import run_selection as selection

ROOT = Path(stacking.__file__).resolve().parent
OWNER_FILTER = (
    "svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer"
    "||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm"
)


def _merged(config, *arguments):
    with patch.object(sys, "argv", ["stacking.py", *arguments]):
        return stacking.merge_configs(stacking.get_default_config(), config, stacking.parse_cli_args())


def test_absent_shipped_and_zero_overrides_keep_the_legacy_count():
    for name in ("config.yaml", "config.yaml.example"):
        config = stacking.load_config_file(ROOT / name)
        assert config["evaluation"]["experiment_run_workers"] == dict.fromkeys(range(1, 6), 0)
        assert config["stacking"]["experiment_runs"] == 1
        merged = _merged(config, "--experiment-runs", "5")
        assert selection.experiment_run_ids(merged) == range(1, 6)
        assert not selection.selected_run_ids(merged)
    assert selection.experiment_run_ids(_merged({})) == range(1, 2)
    config = {"evaluation": {"experiment_run_workers": {2: 1, 9: 1}}, "stacking": {"experiment_runs": 5}}
    merged = _merged(config, "--experiment-run-workers", "1=0")
    assert merged["evaluation"]["experiment_run_workers"] == {1: 0}
    assert selection.experiment_run_ids(merged) == range(1, 6)
    assert "sequential" in selection.describe_runs(merged)
    assert selection.selected_run_ids(config) == (2, 9)


@pytest.mark.parametrize(
    ("workers", "expected"),
    [("1=1,2=1,3=0,4=0,5=0", (1, 2)), ("2=1", (2,)), ("6=1,2=1", (2, 6)), ("12=1,3=0,10=1", (10, 12))],
)
def test_exact_selection_replaces_the_file_map(workers, expected):
    config = {"evaluation": {"experiment_run_workers": {"1": 1, 27: 1}}}
    merged = _merged(config, "--experiment-runs", "5", "--experiment-run-workers", workers)
    assert selection.experiment_run_ids(merged) == expected
    assert merged["stacking"]["experiment_runs"] == 5
    assert "selected IDs " + ", ".join(map(str, expected)) in selection.describe_runs(merged)


def test_config_only_uses_pristine_seeds_and_numeric_order():
    original = {
        "evaluation": {"experiment_run_workers": {"6": 1, 2: 1, 1: 1, 3: 0}},
        "dataset": {"random_state": 8},
        "automl": {"random_state": 91},
        "models": {"random_forest": {"random_state": 11}},
    }
    config = stacking.merge_configs(stacking.get_default_config(), original, None)
    before = copy.deepcopy(config)
    assert selection.experiment_run_ids(config) == (1, 2, 6)
    for run, seed in ((1, 42), (2, 43), (6, 47)):
        current = stacking.build_experiment_run_config(config, run)
        assert current["stacking"]["experiment_run"] == run
        assert current["evaluation"]["random_state"] == seed
        assert current["dataset"]["random_state"] == 8 + run - 1
        assert current["automl"]["random_state"] == 91 + run - 1
        assert current["models"]["random_forest"]["random_state"] == 11 + run - 1
        assert stacking.build_experiment_run_filename("cache.csv", run) == f"cache_Run_{run}.csv"
    assert config == before
    assert selection.selected_run_ids(
        {"evaluation": {"experiment_run_workers": dict.fromkeys(range(1, 513), 1)}}
    ) == tuple(range(1, 513))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "0=1",
        "-1=1",
        "01=1",
        "+2=1",
        "٢=1",
        "2.0=1",
        "1=2",
        "2=01",
        "1=true",
        "1==0",
        "1=1,",
        "1=1,,2=1",
        "2",
        "2=1,2=0",
        "2=1 3=0",
        "4294967296=1",
    ],
)
def test_invalid_cli_never_reaches_enrollment(text, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["stacking.py", "--experiment-run-workers", text])
    with patch("utils.oom_supervisor.maybe_supervise", side_effect=AssertionError("enrollment")):
        with pytest.raises(SystemExit) as error:
            boot_recovery.maybe_stacking_boot_launch(str(ROOT / "stacking.py"))
        assert error.value.code == 2


@pytest.mark.parametrize(
    "mapping",
    [
        "{1: 1, 1: 0}",
        "{2: 1, '2': 0}",
        "{01: 1}",
        "{'01': 1}",
        "{0x10: 1}",
        "{+1: 1}",
        "{1.0: 0}",
        "{true: 1}",
        "{1: true}",
        "{1: '0'}",
        "{1: 1.0}",
        "{1: 01}",
        "{-1: 0}",
        "{1: 2}",
        "{1: -1}",
        "{0: 1}",
        "null",
        "[1, 0]",
        "'2=1'",
        "{1: 1}\n  experiment_run_workers: {2: 1}",
        "{1: 1}\nevaluation: {}",
    ],
)
def test_raw_yaml_rejects_ambiguous_values_before_safe_loader_loses_them(tmp_path, mapping):
    path = tmp_path / "config.yaml"
    path.write_text(f"evaluation:\n  experiment_run_workers: {mapping}\n")
    with pytest.raises(selection.RunSelectionError, match="experiment_run_workers"):
        stacking.load_config_file(path)


def test_yaml_merge_keys_and_unrelated_semantics():
    parsed = selection.load_yaml(
        "other: {foo: first, foo: last}\nworkers: &w {2: 1, '11': 1}\nevaluation: {experiment_run_workers: *w}"
    )
    assert parsed["other"] == {"foo": "last"}
    assert selection.selected_run_ids(parsed) == (2, 11)
    with pytest.raises(selection.RunSelectionError, match="Duplicate"):
        selection.load_yaml("workers: &w {2: 1}\nevaluation: {experiment_run_workers: {<<: *w, '2': 0}}")


@pytest.mark.parametrize("workers", [{True: 1}, {1.0: 1}, {1: False}, {2: "1"}, {2: 1, "2": 1}, None, [1], "1=1"])
def test_programmatic_mapping_is_strict(workers):
    with pytest.raises(selection.RunSelectionError):
        selection.apply_selection({"evaluation": {"experiment_run_workers": workers}})


@pytest.mark.parametrize("seed", [True, 3.2, -1, 2**32])
def test_invalid_seeds_are_rejected_before_launch(seed):
    with pytest.raises(selection.RunSelectionError, match="dataset.random_state"):
        selection.validate_launch({"dataset": {"random_state": seed}}, ["--experiment-run-workers", "2=1"])


@pytest.mark.parametrize(
    "arguments",
    [
        ["--rerun-cached-experiments"],
        ["--prune-completed-models", "apply", "--dataset-path", "missing"],
        ["--cache-statistics-only", "--dataset-path", "missing"],
        ["--feature-set-workers", "full=1"],
    ],
)
def test_incompatible_modes_rejected_in_both_parsers(arguments):
    active = {"evaluation": {"experiment_run_workers": {1: 1, 2: 1}}}
    with pytest.raises(selection.RunSelectionError):
        selection.validate_launch(active, arguments)
    with pytest.raises(selection.RunSelectionError):
        _merged(active, *arguments)
    _merged(active, *arguments, "--experiment-run-workers", "1=0")


def test_feature_override_and_platform_capability(monkeypatch):
    nested = {"evaluation": {"feature_set_workers": {"full": 1}}}
    _merged(nested, "--experiment-run-workers", "2=1")
    _merged(nested, "--feature-set-workers", "full=0", "--experiment-run-workers", "1=1,2=1")
    monkeypatch.setattr(selection, "sys", SimpleNamespace(platform="win32"))
    with pytest.raises(selection.RunSelectionError, match="Linux or macOS"):
        selection.validate_launch({}, ["--experiment-run-workers", "2=1,6=1"])
    selection.validate_launch({}, ["--cache-recovery-only", "--experiment-run-workers", "2=1,6=1"])
    selection.validate_launch({}, ["--experiment-run-workers", "2=1"])
    selection.validate_launch({}, ["--experiment-runs", "5"])


@pytest.mark.parametrize("mode", ["--separate-files", "--both"])
def test_separate_files_never_silently_discard_feature_workers(mode):
    arguments = [mode, "--feature-set-workers", "full=1"]
    _merged({}, *arguments)
    arguments += ["--experiment-run-workers", "2=1"]
    with pytest.raises(selection.RunSelectionError, match="--combined-files"):
        selection.validate_launch({}, arguments)
    with pytest.raises(selection.RunSelectionError, match="--combined-files"):
        _merged({}, *arguments)
    _merged({}, *arguments, "--feature-set-workers", "full=0")


def test_help_and_duplicate_cli(capsys):
    with pytest.raises(SystemExit) as help_exit:
        _merged({}, "--help")
    assert help_exit.value.code == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "Positive entries select only those IDs" in output
    assert "--experiment-run-workers" in output
    with pytest.raises(SystemExit) as invalid:
        _merged({}, "--experiment-run-workers", "1=1", "--experiment-run-workers", "2=1")
    assert invalid.value.code == 2
    assert "one comma-separated map" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="The detached Make recipe requires POSIX sessions")
def test_detached_full_recipe_preserves_both_owner_filters(tmp_path):
    # Run the actual detached recipe in an isolated directory. Supply only a recording
    # entry point. The original shell metacharacters must arrive as one literal value.
    script = tmp_path / "stacking.py"
    script.write_text("import json,sys\nprint(json.dumps(sys.argv))\n")
    label = "DDoSDetector-StackingFull-CIC0112-AugOnly-NoModelRecovery"
    args = (
        f"--process-name {label} --dataset-path ./Datasets/CICDDoS2019/01-12/ "
        "--feature-sets full,pca,rfe,ga,extra_trees --n-jobs 1 --feature-extraction-n-jobs 1 "
        "--feature-set-workers full=0,pca=0,rfe=0,ga=0,extra_trees=0 --experiment-runs 5 "
        "--enable-augmentation --test-augmentation --disable-model-recovery --disable-explainability "
        "--sort-pending-by-elapsed-time"
    )
    target = OWNER_FILTER.replace("svm||", "svm||gradient_boosting||")
    for index, expression in enumerate((OWNER_FILTER, "0||" + OWNER_FILTER, target)):
        workers = ("", " --experiment-run-workers 2=1,6=1", " --experiment-run-workers 1=1,2=1")[index]
        if index == 2:
            args = args.replace("CIC0112-AugOnly", "CIC0112-Runs12-AugOnly")
        logfile = f"{label}-{index}.log"
        subprocess.run(
            [
                "make",
                "-f",
                str(ROOT / "Makefile"),
                "-o",
                "experiment-dependencies",
                # Keep this argument-only fixture independent of real host services.
                "PREPARE_EXPERIMENT=",
                "stacking-full",
                "DETACH=True",
                f"PYTHON={sys.executable}",
                "CLEAR_CMD=:",
                f"LOG_FILE={logfile}",
                f'ARGS={args}{workers} --skip-combinations "{expression}"',
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            check=True,
            timeout=15,
            capture_output=True,
        )
        argv = json.loads((tmp_path / "Logs" / logfile).read_text())
        assert argv[1:12] == [
            "--verbose",
            "--combined-files",
            "--disable-stacking",
            "--enable-augmentation",
            "--test-augmentation",
            "--enable-feature-selection",
            "--enable-hyperparameters",
            "--disable-automl",
            "--dataset-file-format=csv",
            "--augmentation-file-format=csv",
            "--enable-memory-watcher",
        ]
        assert argv[-1] == expression
        config = _merged({}, *argv[1:])
        assert selection.experiment_run_ids(config) == (range(1, 6), (2, 6), (1, 2))[index]
        assert config["stacking"]["skip_combinations"] == [expression]
        plan = [("Full Features", False, None, "KNN"), ("Full Features", False, 0.25, "KNN")]
        eligible, _ = stacking.apply_skip_combination_rules(
            plan, config["stacking"]["compiled_skip_combinations"], "CLI"
        )
        assert eligible == plan[1 if index == 1 else 0 :]


def test_programmatic_entry_replaces_yaml_before_logging(tmp_path, monkeypatch):
    settings = tmp_path / "config.yaml"
    settings.write_text("evaluation: {experiment_run_workers: {1: 1, 3: 1}}\ntelegram: {enabled: false}\n")
    monkeypatch.setattr(stacking, "CONFIG", {})
    with patch.object(stacking, "initialize_logger") as logger, patch.object(stacking, "main") as run:
        stacking.run_stacking_pipeline(settings, evaluation={"experiment_run_workers": {"2": 1}})
        assert selection.selected_run_ids(run.call_args.kwargs["config"]) == (2,)
        logger.assert_called_once()
        logger.reset_mock()
        run.reset_mock()
        with pytest.raises(selection.RunSelectionError):
            stacking.run_stacking_pipeline(settings, evaluation={"experiment_run_workers": {0: 1}})
        logger.assert_not_called()
        run.assert_not_called()
        stacking.run_stacking_pipeline(settings, execution={"cache_recovery_only": True})
        logger.assert_not_called()
        assert selection.selected_run_ids(run.call_args.kwargs["config"]) == (1, 3)


def test_direct_json_diagnostic_does_not_launch_or_modify_inputs(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "evaluation: {experiment_run_workers: {3: 1}}\n"
        "stacking:\n  enabled_classifiers: ['KNN']\n"
        "  methods: {augmentation: false, hyperparameter_optimization: false, automl: false, "
        "stacking: false, feature_selection: false}\ntelegram: {enabled: false}\n"
    )
    source = tmp_path / "source.csv"
    source.write_text("a,b,Label\n" + "1,2,A\n2,3,B\n" * 5)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    process = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(ROOT / "stacking.py"),
            "--config",
            str(config),
            "--cache-recovery-only",
            "--cache-recovery-format",
            "json",
            "--separate-files",
            "--dataset-path",
            str(source),
            "--experiment-run-workers",
            "2=1,6=1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    assert process.stderr == ""
    result = json.loads(process.stdout)
    assert [(row["run"], row["seed"], row["pending"]) for row in result["runs"]] == [(2, 43, 1), (6, 47, 1)]
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
