"""Characterize the complete Stacking parser and Make presets without running entry-point initialization."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from Scripts.parser_metadata import snapshot
from utils.stacking import (
    cli_config,
    gradient_prediction,
    gradient_training,
    random_forest_prediction,
    run_configuration,
)

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = "b9f639daf3dc461e04f3d8b78e1e4855579532c7cb45b4c6cda8aaddfcc79ad6"
_METADATA = "7bfed9ebaa0f1cc0a13acab63605280dd9b1a6055eb9ab106be82763914d0952"


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load the reviewed factory, parser and four count adapters with guarded runtime boundaries."""
    path = _ROOT / "stacking.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review Stacking parser and count validators before extracting definitions")
    functions = {node.lineno: node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef)}
    selected: list[ast.stmt] = [functions[line] for line in (1414, 1426, 1599, 1611, 1625, 1665)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [path.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Capture the complete Stacking declaration set even when native parsing exits early."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    forbidden = Mock(side_effect=AssertionError("unexpected Stacking startup"))
    scope: dict[str, Any] = {
        "__name__": "stacking",
        "Any": Any,
        "argparse": SimpleNamespace(ArgumentParser=record),
        "sys": sys,
        "cli_config": cli_config,
        "run_configuration": run_configuration,
        "validate_gradient_training_workers": gradient_training.validate_gradient_training_workers,
        "validate_gradient_prediction_rows": gradient_prediction.validate_gradient_prediction_rows,
        "validate_rf_prediction_workers": random_forest_prediction.validate_rf_prediction_workers,
        "send_exception_via_telegram": forbidden,
        "maybe_stacking_boot_launch": forbidden,
        "_initial_title": forbidden,
        "initialize_config": forbidden,
        "initialize_logger": forbidden,
        "main": forbidden,
        "captured": captured,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), path.name, "exec"), scope)
    return SimpleNamespace(**scope)


def test_stacking_contract(pipeline: SimpleNamespace) -> None:
    """Bind all facade and pipeline declarations, native defaults and the exact injected cache callbacks."""
    args = pipeline.parse_cli_args()
    parser = pipeline.captured[0]
    assert len(parser._actions) == 86
    assert sum(len(action.option_strings) for action in parser._actions) == 88
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    actions = parser._option_string_actions
    assert actions["--rerun-cached-experiments"].type is pipeline.validate_cached_rerun_count
    assert actions["--max-cached-experiments"].type is pipeline.validate_max_cached_experiments
    assert args.config is args.process_name is args.rf_profile is None
    assert args.gb_training_workers is args.gb_prediction_block_rows is args.rf_prediction_workers is None
    assert args.enable_automl is args.enable_stacking is args.enable_augmentation is None
    assert args.allow_generator_holdout is args.verbose is args.test_augmentation is False
    assert args.experiment_run_workers is args.pending_metric_sort is args.auto_restart_on_oom is None
    parser.set_defaults(rf_profile=False)
    assert sha256(snapshot(parser).encode()).hexdigest() != _METADATA


def _preset(target: str) -> list[str]:
    """Read the literal Make recipe between its worker and trailing ARGS without evaluating Make or a shell."""
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = makefile.split(f"\n{target}: experiment-dependencies\n", 1)[1].split("\n\n", 1)[0]
    command = recipe.splitlines()[-1]
    prefix = "\t$(call RUN_AND_LOG, ./stacking.py "
    suffix = "$(ARGS))"
    assert command.startswith(prefix) and command.endswith(suffix)
    return shlex.split(command[len(prefix) : -len(suffix)])


def test_stacking_presets(pipeline: SimpleNamespace) -> None:
    """Verify both Make recipes and show that trailing CLI switches can reverse both disabled methods."""
    assert _preset("stacking") == []
    baseline = pipeline.parse_cli_args()
    preset = _preset("stacking-full")
    sys.argv[1:] = preset
    full = pipeline.parse_cli_args()
    assert vars(full) == {
        **vars(baseline),
        "verbose": True,
        "combined_files_flag": True,
        "enable_stacking": False,
        "enable_augmentation": True,
        "test_augmentation": True,
        "enable_feature_selection": True,
        "enable_hyperparameters": True,
        "enable_automl": False,
        "dataset_file_format": "csv",
        "augmentation_file_format": "csv",
        "enable_memory_watcher": True,
    }
    sys.argv.extend(
        [
            "--enable-stacking",
            "--enable-automl",
            "--enable-augmentation",
            "--disable-augmentation",
            "--no-test-augmentation",
            "--separate-files",
            "--disable-memory-watcher",
        ]
    )
    changed = pipeline.parse_cli_args()
    assert changed.enable_stacking is changed.enable_automl is True
    assert changed.enable_augmentation is changed.test_augmentation is False
    assert changed.combined_files_flag is changed.enable_memory_watcher is False


def test_stacking_runtime_inputs(pipeline: SimpleNamespace) -> None:
    """Preserve spaced paths, exact holdout consent, worker assignments and independent recovery controls."""
    sys.argv.extend(
        [
            "--config=profiles/stacking one.yaml",
            "--process-name=stacking one",
            "--dataset-path",
            "data set/input.csv",
            "--gb-profile-dir=profile output",
            "--gb-detailed-profile",
            "--gb-training-workers=4",
            "--gb-prediction-block-rows=0",
            "--rf-prediction-workers=8",
            "--no-rf-profile",
            "--allow-generator-holdout",
            "--experiment-run-workers=6=1,2=1,1=0",
            "--no-auto-restart-on-oom",
            "--oom-restart-delay=0",
            "--boot-recovery=disabled",
            "--disable-provenance",
            "--disable-model-recovery",
            "--rerun-cached-experiments=+2",
            "--max-cached-experiments=8",
        ]
    )
    args = pipeline.parse_cli_args()
    assert args.config == "profiles/stacking one.yaml" and args.process_name == "stacking one"
    assert args.dataset_path == "data set/input.csv" and args.gb_profile_dir == "profile output"
    assert args.gb_detailed_profile is args.allow_generator_holdout is True
    assert (args.gb_training_workers, args.gb_prediction_block_rows, args.rf_prediction_workers) == (4, 0, 8)
    assert args.experiment_run_workers == {6: 1, 2: 1, 1: 0}
    assert args.rf_profile is args.auto_restart_on_oom is args.provenance_enabled is args.enable_model_recovery is False
    assert args.oom_restart_delay == 0 and args.boot_recovery == "disabled"
    assert (args.rerun_cached_experiments, args.max_cached_experiments) == (2, 8)


@pytest.mark.parametrize("metric", ["f1", "accuracy", "metrics"])
def test_stacking_pending_sort(pipeline: SimpleNamespace, metric: str) -> None:
    """Map each dynamically registered metric to its own pending-sort value before configuration validation."""
    sys.argv.extend([f"--sort-pending-by-{metric}", "--cache-recovery-only", "--cache-recovery-format=json"])
    args = pipeline.parse_cli_args()
    assert args.pending_metric_sort == metric and args.sort_pending_by_elapsed_time is None
    assert args.cache_recovery_only is True and args.cache_recovery_format == "json"


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--allow-generator-hold"], "Spell --allow-generator-holdout in full to acknowledge generator exposure"),
        (["--cache-statistics-only"], "--cache-statistics-only requires an explicit --dataset-path"),
        (
            ["--prune-completed-models=preview"],
            "--prune-completed-models requires an explicit --dataset-path (one CSV or one combined dataset directory)",
        ),
        (["--max-cached-experiments=3"], "--max-cached-experiments requires --rerun-cached-experiments"),
        (["--max-cached-experiments=0"], "--max-cached-experiments must be a positive integer"),
        (["--rerun-cached-experiments=2.5"], "--rerun-cached-experiments must be a positive integer"),
        (["--gb-training-workers=5"], "invalid validate_gradient_training_workers value"),
        (["--gb-prediction-block-rows=-1"], "invalid validate_gradient_prediction_rows value"),
        (["--rf-prediction-workers=9"], "invalid validate_rf_prediction_workers value"),
        (["--rf-profile", "--no-rf-profile"], "not allowed with argument --rf-profile"),
        (["--experiment-run-workers=01=1"], "expects RUN=0 or RUN=1"),
        (["--experiment-run-workers=1=1,1=0"], "Duplicate --experiment-run-workers entry for Run 1"),
        (["--experiment-run-workers=1=1", "--experiment-run-workers=2=1"], "supply one comma-separated map"),
        (
            ["--sort-pending-by-accuracy", "--sort-pending-by-f1"],
            "not allowed with argument --sort-pending-by-accuracy",
        ),
        (["--no-auto-restart-on-oom", "--auto-restart-on-oom"], "not allowed with argument --no-auto-restart-on-oom"),
    ],
)
def test_stacking_parse_errors(
    pipeline: SimpleNamespace, argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require native Stacking errors and post-parse conflicts to exit on stderr without a notification."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as stopped:
        pipeline.parse_cli_args()
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert not out and err.startswith("usage: stacking.py ")
    assert "stacking.py: error:" in err and message in err.splitlines()[-1]
    pipeline.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize("argv", [["-h"], ["--help"], ["--cache-statistics-only", "--help"]])
def test_stacking_native_help(
    pipeline: SimpleNamespace, argv: list[str], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Capture the full native help stream before Stacking cross-option checks and runtime initialization."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as stopped:
        pipeline.parse_cli_args()
    assert stopped.value.code == 0
    assert capsys.readouterr() == (pipeline.captured[0].format_help(), "")
    assert not list(tmp_path.iterdir())
    pipeline.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize("mode", ["--cache-statistics-only", "--prune-completed-models=preview"])
def test_stacking_maintenance_path(pipeline: SimpleNamespace, mode: str, tmp_path: Path) -> None:
    """Accept an explicit maintenance path at parse time without probing its existence or opening the cache."""
    sys.argv.extend([mode, "--dataset-path", "missing data/sample.csv"])
    args = pipeline.parse_cli_args()
    assert args.dataset_path == "missing data/sample.csv"
    assert args.cache_statistics_only is (mode == "--cache-statistics-only")
    assert args.prune_completed_models == (None if args.cache_statistics_only else "preview")
    assert not list(tmp_path.iterdir())


def test_entry_guidance(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check entry notes against the real declaration prefix and reject incomplete guidance before publication."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_stacking import entry_notes

    pipeline.parse_cli_args()
    complete = pipeline.captured[0]
    assert sha256(snapshot(complete).encode()).hexdigest() == _METADATA
    monkeypatch.setattr(cli_config, "register_pipeline_options", Mock(return_value=None))
    sys.argv.append("--help")
    with pytest.raises(SystemExit) as stopped:
        pipeline.parse_cli_args()
    assert stopped.value.code == 0
    parser = pipeline.captured[-1]
    assert capsys.readouterr() == (parser.format_help(), "")
    notes = entry_notes()
    assert len(notes) == len(parser._actions) == 10
    assert [note.key for note in notes] == [(action.option_strings[0],) for action in complete._actions[:10]]
    expected = snapshot(parser)
    page = render_arguments(parser, expected, notes)
    assert page == render_arguments(parser, expected, entry_notes())
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
    for detail in (
        "At most one of --rf-profile, --no-rf-profile",
        "stacking.gradient_boosting_performance.profile_directory",
        "stacking.gradient_boosting_performance.detailed_profile",
        "stacking.gradient_boosting_performance.training_workers",
        "stacking.gradient_boosting_performance.prediction_block_rows",
        "stacking.random_forest_performance.prediction_workers",
        "stacking.random_forest_performance.profile",
        "DDOS_GB_PROFILE_DIR",
        "DDOS_GB_DETAILED_PROFILE=1",
        "DDOS_GB_PREDICTION_BLOCK_ROWS",
        "Explicit false overrides YAML true",
        "runtime.process_name",
        "execution.process_name",
        "stacking.process_name",
    ):
        assert detail in page


def test_entry_settings(pipeline: SimpleNamespace) -> None:
    """Preserve repeated value order and explicit zero and false over configured diagnostic settings."""
    from utils.process_name import resolve_runtime_process_name

    forest = {"prediction_workers": 4, "profile": True}
    config: dict[str, Any] = {
        "stacking": {"random_forest_performance": forest},
        "runtime": {"process_name": "YAML name"},
    }
    defaults = pipeline.parse_cli_args()
    resolve = random_forest_prediction.resolve_rf_prediction_settings
    assert resolve(config, defaults) == forest
    assert resolve({}, defaults) == {"prediction_workers": "auto", "profile": False}
    assert resolve_runtime_process_name(defaults.process_name, "stacking.py", config=config) == "YAML name"
    sys.argv.extend(
        [
            "--config=one.yaml",
            "--config=data two.yaml",
            "--process-name=  trial two  ",
            "--gb-profile-dir=timing logs",
            "--gb-detailed-profile",
            "--gb-training-workers=04",
            "--gb-prediction-block-rows=00",
            "--rf-prediction-workers=8",
            "--rf-prediction-workers=0",
            "--no-rf-profile",
        ]
    )
    args = pipeline.parse_cli_args()
    assert args.config == "data two.yaml"
    assert resolve_runtime_process_name(args.process_name, "stacking.py", config=config) == "trial two"
    assert resolve(config, args) == {"prediction_workers": 0, "profile": False}
    assert (args.gb_training_workers, args.gb_prediction_block_rows) == (4, 0)
    unused = Mock(side_effect=AssertionError("unexpected resource validator"))
    cli_config.apply_resource_and_cache_overrides(config, args, unused, unused, unused, unused, unused)
    assert config["stacking"]["gradient_boosting_performance"] == {
        "profile_directory": "timing logs",
        "detailed_profile": True,
    }
    with pytest.raises(ValueError):
        random_forest_prediction.validate_rf_prediction_workers("04")


def test_prediction_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm that prediction reads the environment after the worker validates the configured row count."""
    name = "DDOS_GB_PREDICTION_BLOCK_ROWS"
    config = {"stacking": {"gradient_boosting_performance": {"prediction_block_rows": 7}}}
    monkeypatch.delenv(name, raising=False)
    assert gradient_prediction.gradient_prediction_rows(config) == 7
    for value, expected in (("0", 0), ("auto", "auto"), ("15", 15), ("-1", 0), ("invalid", 0)):
        monkeypatch.setenv(name, value)
        assert gradient_prediction.gradient_prediction_rows(config) == expected


def test_complete_stacking_guidance(pipeline: SimpleNamespace, tmp_path: Path) -> None:
    """Match all 88 spellings to their native action headings without starting a worker or writing files."""
    from Scripts import help_stacking

    pipeline.parse_cli_args()
    parser = pipeline.captured[0]
    arguments = help_stacking.options(parser)
    assert help_stacking.METADATA_SHA256 == _METADATA
    assert arguments.parser is parser and arguments.snapshot == snapshot(parser)
    assert len(arguments.notes) == len(parser._actions) == 86
    page = help_stacking.section(arguments)
    headings = [line.split("  ", 1)[0] for line in page.splitlines() if line.startswith("-")]
    assert len(headings) == 86
    grouped = [action for group in parser._action_groups for action in group._group_actions]
    assert sum(len(action.option_strings) for action in grouped) == 88
    for action, heading in zip(grouped, headings, strict=True):
        assert heading == parser._get_formatter()._format_action_invocation(action)
        for name in action.option_strings:
            assert name in heading.replace(",", " ").split()
    assert page == help_stacking.section(help_stacking.options(parser))
    assert snapshot(parser) == arguments.snapshot
    pipeline.send_exception_via_telegram.assert_not_called()
    pipeline.maybe_stacking_boot_launch.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_stacking_note_drift(pipeline: SimpleNamespace) -> None:
    """Reject each missing action, duplicated guidance and notes left behind by a removed option."""
    from dataclasses import replace

    from Scripts import help_stacking

    pipeline.parse_cli_args()
    arguments = help_stacking.options(pipeline.captured[0])
    notes = arguments.notes
    for index, note in enumerate(notes):
        incomplete = notes[:index] + notes[index + 1 :]
        with pytest.raises(ValueError, match="missing argument note") as error:
            help_stacking.section(replace(arguments, notes=incomplete))
        assert str(note.key) in str(error.value)
    with pytest.raises(ValueError, match="duplicate argument note"):
        help_stacking.section(replace(arguments, notes=notes + notes[:1]))
    stale = replace(notes[0], key=("--retired",))
    with pytest.raises(ValueError, match="unused argument note"):
        help_stacking.section(replace(arguments, notes=notes + (stale,)))


def test_stacking_declaration_drift(pipeline: SimpleNamespace) -> None:
    """Reject a changed default both before capturing arguments and after the original snapshot was taken."""
    from dataclasses import replace

    from Scripts import help_stacking

    pipeline.parse_cli_args()
    parser = pipeline.captured[0]
    original = help_stacking.options(parser)
    parser.set_defaults(rf_profile=True)
    with pytest.raises(ValueError, match="metadata differs"):
        help_stacking.section(original)
    with pytest.raises(ValueError, match="metadata differs"):
        help_stacking.section(replace(original, snapshot=snapshot(parser)))
    with pytest.raises(ValueError, match="metadata differs"):
        help_stacking.options(parser)


def test_assembly_is_independent(pipeline: SimpleNamespace, tmp_path: Path) -> None:
    """Build fresh declarations without interpreting invalid process arguments or invoking launch hooks."""
    from Scripts import help_stacking

    sys.argv.append("--unknown-stacking-option")
    first = pipeline._build_cli_parser()
    original = help_stacking.section(help_stacking.options(first))
    first.set_defaults(rf_profile=True)
    second = pipeline._build_cli_parser()
    assert first is not second
    assert help_stacking.section(help_stacking.options(second)) == original
    assert second.parse_args([]).rf_profile is None
    assert sys.argv == ["stacking.py", "--unknown-stacking-option"]
    assert not list(tmp_path.iterdir())
    for hook in (pipeline.maybe_stacking_boot_launch, pipeline.initialize_config, pipeline.initialize_logger):
        hook.assert_not_called()
    with pytest.raises(SystemExit) as error:
        pipeline.parse_cli_args()
    assert error.value.code == 2
    pipeline.send_exception_via_telegram.assert_not_called()


def test_offline_equivalence(pipeline: SimpleNamespace) -> None:
    """Match all worker declarations except the five runtime-only converters and preserve native usage."""
    from Scripts import help_stacking

    worker = pipeline._build_cli_parser()
    display = help_stacking.display_options()
    assert worker.format_help() == display.parser.format_help()
    assert sha256(snapshot(worker).encode()).hexdigest() == _METADATA
    for flag in (
        "--gb-training-workers",
        "--gb-prediction-block-rows",
        "--rf-prediction-workers",
        "--rerun-cached-experiments",
        "--max-cached-experiments",
    ):
        assert worker._option_string_actions[flag].type is not None
        worker._option_string_actions[flag].type = None
    assert snapshot(worker) == display.snapshot


def test_early_stacking_help(tmp_path: Path) -> None:
    """Check mixed and malformed help with a startup tripwire and no site packages, data or bytecode writes."""
    import shutil
    import subprocess

    from Scripts import help_stacking

    root = tmp_path / "offline help"
    root.mkdir()
    for module in (
        "stacking",
        "Scripts/help_stacking",
        "Scripts/help_pages",
        "Scripts/help_arguments",
        "Scripts/help_recovery",
        "Scripts/parser_metadata",
        "utils/__init__",
        "utils/stacking/__init__",
        "utils/boot_policy",
        "utils/oom_policy",
        "utils/provenance_options",
        "utils/label_detection",
        "utils/stacking/cli_config",
        "utils/stacking/target_resolution",
        "utils/stacking/run_selection",
        "utils/stacking/augmentation_selection",
    ):
        path = Path(module + ".py")
        (root / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(_ROOT / path, root / path)
    for name in ("setproctitle", "utils/boot_recovery"):
        (root / f"{name}.py").write_text('"Fail on startup imports."\nraise AssertionError("startup")\n')
    files = set(root.rglob("*"))
    expected = help_stacking.section(help_stacking.display_options())
    for argv in (["--help"], ["-h"], ["--cache-statistics-only", "--help"], ["--help=bad"], ["-h=bad"]):
        result = subprocess.run(
            [sys.executable, "-S", "-W", "error", "stacking.py", *argv],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            env={"PYTHONUTF8": "1"},
        )
        if "bad" in argv[-1]:
            assert result.returncode == 2 and "error:" in result.stderr
        else:
            assert result.returncode == 0 and not result.stderr
            assert result.stdout.endswith("\nArgument details\n" + expected + "\n")
        assert set(root.rglob("*")) == files
