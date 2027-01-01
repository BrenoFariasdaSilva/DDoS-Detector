"""Check staged Stacking help against native actions and configuration consumers without starting the worker."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from Scripts.help_arguments import Note, _argument
from Scripts.help_stacking import data_notes
from utils.stacking import cli_config, dataset_metadata, target_resolution


@pytest.fixture
def parser() -> argparse.ArgumentParser:
    """Supply the real shared declarations with inert count converters for cases outside cache validation."""
    cli = argparse.ArgumentParser(prog="stacking.py")
    cli_config.register_pipeline_options(cli, int, int)
    return cli


def _pages(parser: argparse.ArgumentParser, flags: tuple[str, ...], notes: tuple[Note, ...]) -> dict[str, str]:
    """Render a reviewed subset in declaration order and reject omitted configuration precedence per action."""
    actions = [action for action in parser._actions if action.option_strings[0] in flags]
    assert tuple(action.option_strings[0] for action in actions) == flags
    assert tuple(note.key for note in notes) == tuple((flag,) for flag in flags)
    formatter = argparse.HelpFormatter(parser.prog, width=100)
    pages = {}
    for flag, action, note in zip(flags, actions, notes, strict=True):
        with pytest.raises(ValueError, match="missing argument detail"):
            _argument(formatter, action, replace(note, precedence=""))
        pages[flag] = "\n".join(_argument(formatter, action, note))
    return pages


def test_data_guidance(parser: argparse.ArgumentParser) -> None:
    """Match all ten dataset controls with their operational settings and target-specific output scope."""
    flags = (
        "--verbose",
        "--csv",
        "--dataset-path",
        "--target-column",
        "--combined-files",
        "--separate-files",
        "--both",
        "--stacking-results-dir",
        "--dataset-file-format",
        "--augmentation-file-format",
    )
    pages = _pages(parser, flags, data_notes())
    for flag, detail in zip(
        flags,
        (
            "execution.verbose",
            "execution.csv_file",
            "execution.dataset_path",
            "dataset.target_column",
            "stacking.combined_files_evaluation",
            "stacking.combined_files_evaluation",
            "--both",
            "stacking.results_dir",
            "stacking.dataset_file_format",
            "stacking.augmentation_file_format",
        ),
        strict=True,
    ):
        assert detail in pages[flag]
    assert "Target-v1-" in pages["--target-column"]
    assert "--both wins in any position" in pages["--both"]
    for flag in ("--dataset-file-format", "--augmentation-file-format"):
        assert "falls back to .csv" in pages[flag] and "loader rejects unsupported" in pages[flag]


@pytest.mark.parametrize(
    "argv, combined, mode",
    [
        ([], True, "combined_files"),
        ([], False, "separate_files"),
        (["--separate-files", "--combined-files"], False, "combined_files"),
        (["--combined-files", "--separate-files"], True, "separate_files"),
        (["--both", "--combined-files"], False, "both"),
        (["--separate-files", "--both"], True, "both"),
    ],
)
def test_dataset_mode(parser: argparse.ArgumentParser, argv: list[str], combined: bool, mode: str) -> None:
    """Verify that both outranks the last single-mode switch and CLI resolution replaces the YAML mode."""
    config: dict[str, Any] = {
        "execution": {"execution_mode": "both"},
        "stacking": {"combined_files_evaluation": combined},
    }
    args = parser.parse_args(argv)
    assert cli_config.resolve_cli_execution_mode(config, args) == mode
    cli_config.apply_execution_overrides(config, args)
    assert config["execution"]["execution_mode"] == mode


def test_dataset_scope(parser: argparse.ArgumentParser, tmp_path: Path) -> None:
    """Preserve spaces and override YAML using the exact CLI target as the output namespace before I/O."""
    config: dict[str, Any] = {"execution": {"csv_file": "old.csv"}, "dataset": {"target_column": "old"}}
    target = "Attack Type"
    args = parser.parse_args(
        [
            "--verbose",
            "--dataset-path",
            str(tmp_path),
            "--csv=sample input.csv",
            "--stacking-results-dir=trial results",
            "--target-column",
            target,
            "--target-column",
            target,
            "--dataset-file-format=CSV",
            "--dataset-file-format=PARQUET",
            "--augmentation-file-format=unknown",
        ]
    )
    cli_config.apply_execution_overrides(config, args)
    cli_config.apply_feature_and_memory_overrides(config, args)
    target_resolution.configure_target(config, args)
    assert config["dataset"]["target_column"] == target
    assert config["execution"]["verbose"] is True
    assert config["execution"]["dataset_path"] == str(tmp_path)
    assert config["execution"]["csv_file"] == "sample input.csv"
    settings = config["stacking"]
    assert Path(settings["results_dir"]) == Path("trial results") / (
        "Target-v1-" + sha256(target.encode()).hexdigest()[:24]
    )
    assert dataset_metadata.resolve_format_extension(settings["dataset_file_format"]) == ".parquet"
    assert dataset_metadata.resolve_format_extension(settings["augmentation_file_format"]) == ".csv"
    assert not list(tmp_path.iterdir())


def test_target_conflicts(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Reject different case on repeated target names and refuse blank overrides before dataset selection."""
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(["--target-column=label", "--target-column=Label"])
    assert stopped.value.code == 2 and "conflicting --target-column values" in capsys.readouterr().err
    with pytest.raises(ValueError, match="nonempty column"):
        target_resolution.configure_target({}, parser.parse_args(["--target-column= "]))


@pytest.fixture
def settings() -> dict[str, Any]:
    """Build fresh Stacking defaults for override checks without loading a YAML profile or creating a worker."""
    from functools import partial

    from utils.stacking import defaults

    return defaults.get_default_config(
        DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES=15.0,
        get_default_explainability_config=defaults.get_default_explainability_config,
        get_default_models_config=defaults.get_default_models_config,
        get_default_stacking_config=partial(defaults.get_default_stacking_config, HPO_DEFAULT_POLICY="exact_or_single"),
    )


def test_method_guidance(parser: argparse.ArgumentParser) -> None:
    """Distinguish AutoML trials and the regular stacking ensemble in the registered action order."""
    from Scripts.help_stacking import method_notes

    flags = (
        "--enable-automl",
        "--disable-automl",
        "--automl-trials",
        "--automl-stacking-trials",
        "--automl-timeout",
        "--enable-hyperparameters",
        "--disable-hyperparameters",
        "--enable-stacking",
        "--disable-stacking",
        "--stacking-only",
        "--automl-only",
    )
    pages = _pages(parser, flags, method_notes())
    for flag, key in zip(
        flags,
        (
            "stacking.methods.automl",
            "stacking.methods.automl",
            "automl.n_trials",
            "automl.stacking_trials",
            "automl.timeout",
            "stacking.methods.hyperparameter_optimization",
            "stacking.methods.hyperparameter_optimization",
            "stacking.methods.stacking",
            "stacking.methods.stacking",
            "stacking.stacking_only",
            "stacking.automl_only",
        ),
        strict=True,
    ):
        assert key in pages[flag]
    for flag in ("--disable-automl", "--disable-stacking"):
        assert "stacking-full" in pages[flag]


def test_method_inputs(parser: argparse.ArgumentParser, settings: dict[str, Any]) -> None:
    """Preserve native defaults and forward signed trial values without applying artificial parser bounds."""
    methods = settings["stacking"]["methods"]
    budget = settings["automl"]
    assert methods["automl"] and methods["stacking"] and methods["hyperparameter_optimization"]
    assert budget["enabled"] is False
    assert [budget[key] for key in ("n_trials", "stacking_trials", "timeout")] == [50, 20, 3600]
    args = parser.parse_args(
        [
            "--disable-stacking",
            "--disable-automl",
            "--enable-hyperparameters",
            "--enable-stacking",
            "--enable-automl",
            "--disable-hyperparameters",
            "--automl-trials=5",
            "--automl-trials=-1",
            "--automl-stacking-trials=0",
            "--automl-timeout=0",
        ]
    )
    cli_config.apply_execution_overrides(settings, args)
    assert methods["automl"] and methods["stacking"] and not methods["hyperparameter_optimization"]
    assert [budget[key] for key in ("n_trials", "stacking_trials", "timeout")] == [-1, 0, 0]


@pytest.mark.parametrize("mode, other", [("stacking", "automl"), ("automl", "stacking")])
def test_isolated_methods(parser: argparse.ArgumentParser, settings: dict[str, Any], mode: str, other: str) -> None:
    """Check that one isolated CLI mode cancels its YAML rival and overrides even later explicit switches."""
    settings["stacking"][other + "_only"] = True
    args = parser.parse_args(
        [
            f"--{mode}-only",
            f"--disable-{mode}",
            f"--enable-{other}",
            "--enable-memory-watcher",
            "--test-augmentation",
            "--enable-explainability",
            "--enable-feature-selection",
            "--enable-hyperparameters",
        ]
    )
    cli_config.apply_execution_overrides(settings, args)
    cli_config.apply_feature_and_memory_overrides(settings, args)
    cli_config.apply_stacking_only_mode(settings)
    cli_config.apply_automl_only_mode(settings)
    assert settings["stacking"][mode + "_only"] and not settings["stacking"][other + "_only"]
    methods = settings["stacking"]["methods"]
    assert methods[mode] and not methods[other]
    assert not any(methods[key] for key in ("hyperparameter_optimization", "feature_selection", "augmentation"))
    assert not settings["execution"]["test_data_augmentation"]
    assert not settings["memory_watcher"]["enabled"] and not settings["explainability"]["enabled"]


def test_method_conflicts(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Fail on simultaneous isolated modes in the CLI or YAML and reject a fractional study timeout."""
    for argv in (["--stacking-only", "--automl-only"], ["--automl-timeout=0.5"]):
        with pytest.raises(SystemExit) as stopped:
            parser.parse_args(argv)
        assert stopped.value.code == 2 and "error:" in capsys.readouterr().err
    with pytest.raises(ValueError, match="cannot both be true"):
        cli_config.apply_automl_only_mode({"stacking": {"stacking_only": True, "automl_only": True}})


@pytest.mark.parametrize("trials", [-1, 0, 1])
def test_ensemble_search_gate(parser: argparse.ArgumentParser, settings: dict[str, Any], trials: int) -> None:
    """Check the independent AutoML ensemble budget with an inert search that returns no candidate."""
    from unittest.mock import Mock

    from utils.stacking.automl_pipeline import run_automl_stacking_phase

    args = parser.parse_args(["--disable-stacking", f"--automl-stacking-trials={trials}"])
    cli_config.apply_execution_overrides(settings, args)
    runtime = Mock()
    runtime.run_automl_stacking_search.return_value = (None, None)
    result = run_automl_stacking_phase(None, None, None, None, None, "data file", settings, _runtime=runtime)
    assert result == (None, None, None)
    assert runtime.run_automl_stacking_search.call_count == int(trials > 0)
    runtime.build_automl_stacking_model.assert_not_called()
    runtime.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize("trials, study", [(-1, True), (0, True), (1, False), (1, True)])
def test_pipeline_search_gate(
    trials: int, study: bool, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop the active pipeline at model construction and verify both studies receive training data only."""
    from unittest.mock import Mock, sentinel

    from utils.stacking import automl_pipeline

    settings["automl"]["stacking_trials"] = trials
    settings["stacking"]["methods"]["stacking"] = False
    monkeypatch.setattr(automl_pipeline, "_automl_columns", Mock(return_value=("label", ["feature"])))
    monkeypatch.setattr(automl_pipeline, "_artifact_directory", Mock(return_value=sentinel.directory))
    runtime = Mock()
    runtime.prepare_automl_training_data.return_value = (
        sentinel.train,
        sentinel.holdout,
        sentinel.labels,
        sentinel.answers,
        sentinel.scaler,
    )
    runtime.run_automl_model_search.return_value = ("sample", {}, sentinel.study if study else None)
    runtime.run_automl_stacking_search.return_value = (None, None)
    runtime.create_model_from_params.side_effect = RuntimeError("stop before model construction")
    with pytest.raises(RuntimeError, match="stop before model construction"):
        automl_pipeline.run_automl_pipeline("input", None, [], "fixture", settings, _runtime=runtime)
    runtime.run_automl_model_search.assert_called_once_with(sentinel.train, sentinel.labels, "input", settings)
    if trials > 0 and study:
        runtime.run_automl_stacking_search.assert_called_once_with(
            sentinel.train, sentinel.labels, sentinel.study, "input", config=settings
        )
    else:
        runtime.run_automl_stacking_search.assert_not_called()
    runtime.evaluate_automl_model_on_test.assert_not_called()
    runtime.export_automl_pipeline_artifacts.assert_not_called()


def test_selection_guidance(parser: argparse.ArgumentParser) -> None:
    """Verify selection controls and the independent warnings for exploratory generator exposure."""
    from Scripts.help_stacking import selection_notes

    flags = (
        "--test-augmentation",
        "--no-test-augmentation",
        "--allow-generator-holdout",
        "--augmentation-selection",
        "--top-n-features",
        "--enable-augmentation",
        "--disable-augmentation",
        "--enable-feature-selection",
        "--disable-feature-selection",
        "--enable-explainability",
        "--disable-explainability",
        "--feature-sets",
        "--features",
    )
    pages = _pages(parser, flags, selection_notes())
    for flag, detail in zip(
        flags,
        (
            "execution.test_data_augmentation",
            "execution.test_data_augmentation",
            "GeneratorHoldout",
            "stacking.augmentation_selection",
            "stacking.top_n_features_heatmap",
            "stacking.methods.augmentation",
            "stacking.methods.augmentation",
            "stacking.methods.feature_selection",
            "stacking.methods.feature_selection",
            "explainability.enabled",
            "explainability.enabled",
            "stacking.feature_sets_config",
            "explicit_features",
        ),
        strict=True,
    ):
        assert detail in pages[flag]
    assert "optimistic" in pages["--allow-generator-holdout"].lower()
    assert "nested_v1" in pages["--augmentation-selection"]


def test_generator_exposure_scope(
    parser: argparse.ArgumentParser, settings: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject strict exposure and isolate exploratory caches, model paths and comparisons by target."""
    from utils.stacking.synthetic_cache import configure_exploration

    args = parser.parse_args(["--target-column=Class", "--allow-generator-holdout"])
    assert args.allow_generator_holdout
    target_resolution.configure_target(settings, args)
    stacking = settings["stacking"]
    before = dict(stacking)
    settings["provenance"] = {"policy": "strict"}
    with pytest.raises(ValueError, match="conflicts with strict provenance"):
        configure_exploration(settings)
    assert stacking == before
    settings["provenance"]["policy"] = "compatibility"
    configure_exploration(settings)
    root = Path(before["results_dir"]) / "GeneratorHoldout"
    assert Path(stacking["results_dir"]) == root and Path(stacking["model_export_base"]) == root / "Models"
    assert Path(stacking["augmentation_comparison_filename"]).name.startswith("GeneratorHoldout-")
    assert stacking["_allow_generator_holdout"] is True
    assert "Scores may be optimistic" in capsys.readouterr().err


def test_selection_inputs(parser: argparse.ArgumentParser, settings: dict[str, Any]) -> None:
    """Check the implicit CLI false value and the distinct replacement rules for strategies and column names."""
    settings["execution"]["test_data_augmentation"] = True
    cli_config.apply_execution_overrides(settings, parser.parse_args([]))
    assert settings["execution"]["test_data_augmentation"] is False
    args = parser.parse_args(
        [
            "--no-test-augmentation",
            "--test-augmentation",
            "--disable-augmentation",
            "--enable-augmentation",
            "--augmentation-selection=legacy",
            "--augmentation-selection=nested_v1",
            "--disable-feature-selection",
            "--enable-feature-selection",
            "--disable-explainability",
            "--top-n-features=1",
            "--feature-sets=full",
            "--feature-sets= PCA,ga,pca,,",
            "--features=old",
            "--features= B,, A, B,XY rate ",
        ]
    )
    cli_config.apply_execution_overrides(settings, args)
    cli_config.apply_feature_and_memory_overrides(settings, args)
    stacking = settings["stacking"]
    assert settings["execution"]["test_data_augmentation"] is True
    assert stacking["methods"]["augmentation"] and stacking["methods"]["feature_selection"]
    assert stacking["top_n_features_heatmap"] == 1 and stacking["augmentation_selection"] == "nested_v1"
    assert settings["explainability"]["enabled"] is False
    features = stacking["feature_sets_config"]
    assert {key for key, value in features.items() if key.startswith("use_") and value} == {"use_pca", "use_ga"}
    assert features["explicit_features"] == ["B", "A", "B", "XY rate"]
    cli_config.apply_feature_and_memory_overrides(settings, parser.parse_args(["--feature-sets=,"]))
    assert not any(value for key, value in features.items() if key.startswith("use_"))
    assert features["explicit_features"] == ["B", "A", "B", "XY rate"]


def test_selection_errors(parser: argparse.ArgumentParser, settings: dict[str, Any]) -> None:
    """Separate parser conflicts from invalid selection settings rejected during the subsequent merge."""
    for argv in (["--enable-explainability", "--disable-explainability"], ["--augmentation-selection=nested"]):
        with pytest.raises(SystemExit) as stopped:
            parser.parse_args(argv)
        assert stopped.value.code == 2
    with pytest.raises(ValueError, match="greater than 0"):
        cli_config.apply_execution_overrides(settings, parser.parse_args(["--top-n-features=0"]))
    for flag in ("--features=, ", "--feature-sets=unknown"):
        with pytest.raises(ValueError, match=flag.partition("=")[0]):
            cli_config.apply_feature_and_memory_overrides(settings, parser.parse_args([flag]))


def test_resource_guidance(parser: argparse.ArgumentParser) -> None:
    """Verify worker, progress and watcher guidance against the registered keys and their independent scopes."""
    from Scripts.help_stacking import resource_notes

    flags = (
        "--n-jobs",
        "--feature-extraction-n-jobs",
        "--feature-set-workers",
        "--experiment-run-workers",
        "--experiment-runs",
        "--training-progress-interval-minutes",
        "--low-memory",
        "--enable-memory-watcher",
        "--disable-memory-watcher",
        "--memory-watch-interval-seconds",
        "--memory-watch-threshold-percent",
        "--enable-memory-tracemalloc",
    )
    pages = _pages(parser, flags, resource_notes())
    for flag, key in zip(
        flags,
        (
            "evaluation.n_jobs",
            "evaluation.feature_extraction_n_jobs",
            "evaluation.feature_set_workers",
            "evaluation.experiment_run_workers",
            "stacking.experiment_runs",
            "evaluation.training_progress_interval_minutes",
            "execution.low_memory",
            "memory_watcher.enabled",
            "memory_watcher.enabled",
            "memory_watcher.sample_interval_seconds",
            "memory_watcher.system_memory_threshold_percent",
            "memory_watcher.capture_tracemalloc",
        ),
        strict=True,
    ):
        assert key in pages[flag]
    assert "4294967295" in pages["--experiment-run-workers"]
    assert "0.1 seconds" in pages["--memory-watch-interval-seconds"]
    assert "even with the watcher disabled" in pages["--memory-watch-threshold-percent"]


def test_run_admission(
    parser: argparse.ArgumentParser, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve sparse run IDs before launch and restore the sequential count with an explicit all-zero map."""
    from utils.stacking import run_selection

    settings["evaluation"]["experiment_run_workers"] = {3: 1}
    settings["stacking"]["experiment_runs"] = 2
    args = parser.parse_args(["--experiment-run-workers=4294967295=1,5=0,2=1"])
    monkeypatch.setattr("sys.platform", "linux")
    run_selection.apply_selection(settings, args)
    assert run_selection.experiment_run_ids(settings) == (2, 4294967295)
    monkeypatch.setattr("sys.platform", "win32")
    with pytest.raises(run_selection.RunSelectionError, match="Linux or macOS"):
        run_selection.apply_selection(settings, args)
    run_selection.apply_selection(settings, parser.parse_args(["--experiment-run-workers=4=0"]))
    assert run_selection.experiment_run_ids(settings) == range(1, 3)


def test_run_worker_conflicts(parser: argparse.ArgumentParser, settings: dict[str, Any]) -> None:
    """Reject parallel run selection with feature workers and require combined mode for one selected run."""
    from utils.stacking import run_selection

    settings["evaluation"]["feature_set_workers"]["full"] = 1
    for workers, mode, detail in (("3=1,2=1", "--combined-files", "Multiple"), ("3=1", "--both", "--combined-files")):
        args = parser.parse_args([f"--experiment-run-workers={workers}", mode])
        with pytest.raises(run_selection.RunSelectionError, match=detail):
            run_selection.apply_selection(settings, args)
    run_selection.apply_selection(settings, parser.parse_args(["--experiment-run-workers=3=1", "--combined-files"]))
    assert run_selection.experiment_run_ids(settings) == (3,)


@pytest.mark.parametrize("entry", ["0=1", "4294967296=1", "01=1", "2=2", "1=1, 2=1", "1=1,1=0"])
def test_invalid_run_maps(parser: argparse.ArgumentParser, entry: str) -> None:
    """Reject out-of-range, ambiguous and duplicate run assignments during argument parsing."""
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args([f"--experiment-run-workers={entry}"])
    assert stopped.value.code == 2


def test_rule_guidance(parser: argparse.ArgumentParser) -> None:
    """Bind ordinary and dynamic switches to registered aliases, filter scopes and current-run policy."""
    from Scripts.help_stacking import rule_notes

    flags = (
        "--skip-combinations",
        "--only-combination",
        "--sort-pending-by-elapsed-time",
        "--no-sort-pending-by-elapsed-time",
        "--sort-pending-by-f1",
        "--sort-pending-by-accuracy",
        "--sort-pending-by-metrics",
        "--no-sort-pending-by-metrics",
    )
    pages = _pages(parser, flags, rule_notes())
    skip = pages["--skip-combinations"]
    assert "--skip-combination " in skip and "stacking.skip_combinations" in skip
    assert "stacking.only_combinations" in pages["--only-combination"]
    for flag in flags[2:4]:
        assert "stacking.sort_pending_by_elapsed_time" in pages[flag]
    for flag in flags[4:]:
        assert "stacking.pending_sort" in pages[flag]


def _apply_rules(settings: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply filter and ordering overrides in place and fail if unrelated numeric validation runs."""
    from unittest.mock import Mock

    unused = Mock(side_effect=AssertionError("unexpected numeric validation"))
    cli_config.apply_resource_and_cache_overrides(settings, args, unused, unused, unused, unused, unused)


def test_rule_selection(parser: argparse.ArgumentParser, settings: dict[str, Any]) -> None:
    """Filter an ordered plan using native alias tables, repeated allowlists and both skip spellings."""
    import ast

    from utils import skip_combinations as rules

    source = Path(__file__).resolve().parents[1] / "stacking.py"
    tables = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source.read_bytes()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("SKIP_RULE_")
        and node.targets[0].id.endswith("_ALIASES")
    }
    aliases = rules.build_alias_lookup(
        tables["SKIP_RULE_FEATURE_ALIASES"],
        tables["SKIP_RULE_CLASSIFIER_ALIASES"],
        tables["SKIP_RULE_HYPERPARAMETER_ALIASES"],
    )
    rules.compile_skip_combination_rules(["model=extra_trees & optimized & 25 || pca & svm"], "CLI", aliases)
    rules.compile_only_combination_rules(["full & stacking & default & 0"], "CLI", aliases)
    stacking = settings["stacking"]
    stacking.update(skip_combinations=["full"], only_combinations=["rfe"])
    args = parser.parse_args(
        [
            "--skip-combinations=pca&50",
            "--skip-combination=knn",
            "--only-combination=full&default&0||knn",
            "--only-combination=pca&optimized",
        ]
    )
    _apply_rules(settings, args)
    assert stacking["skip_combinations"] == ["pca&50", "knn"]
    assert stacking["only_combinations"] == ["full&default&0||knn", "pca&optimized"]
    allowed = rules.compile_only_combination_rules(stacking["only_combinations"], "CLI", aliases)
    excluded = rules.compile_skip_combination_rules(stacking["skip_combinations"], "CLI", aliases)
    plan: list[tuple[str, bool, float | None, str]] = [
        ("Full Features", False, None, "SVM"),
        ("Full Features", False, None, "KNN"),
        ("PCA Components", True, 0.50, "SVM"),
        ("PCA Components", True, 0.25, "SVM"),
        ("RFE Features", False, None, "SVM"),
    ]
    selected, _ = rules.apply_only_combination_rules(plan, allowed, "CLI")
    assert selected == plan[:4]
    remaining, _ = rules.apply_skip_combination_rules(selected, excluded, "CLI")
    assert remaining == [plan[0], plan[3]]
    for invalid in ("full&pca", "101", "svm&&full", "unknown"):
        with pytest.raises(ValueError):
            rules.compile_only_combination_rules([invalid], "CLI", aliases)


@pytest.mark.parametrize(
    "switch, elapsed, metrics",
    [
        ("--no-sort-pending-by-elapsed-time", False, True),
        ("--no-sort-pending-by-metrics", True, False),
        ("--sort-pending-by-elapsed-time", True, False),
        ("--sort-pending-by-f1", False, True),
        ("--sort-pending-by-accuracy", False, True),
        ("--sort-pending-by-metrics", False, True),
    ],
)
def test_sort_overrides(
    parser: argparse.ArgumentParser, settings: dict[str, Any], switch: str, elapsed: bool, metrics: bool
) -> None:
    """Distinguish disabling one YAML preference from explicitly selecting a competing ordering policy."""

    from utils.stacking import pending_sort

    stacking = settings["stacking"]
    stacking["pending_sort"]["enabled"] = stacking["sort_pending_by_elapsed_time"] = True
    args = parser.parse_args([switch, switch])
    _apply_rules(settings, args)
    pending_sort.apply_cli_policy(settings, args)
    assert stacking["sort_pending_by_elapsed_time"] is elapsed
    assert pending_sort.resolve_policy(settings).enabled is metrics
