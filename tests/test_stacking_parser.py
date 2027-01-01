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
_SOURCE = "9d3cbd9a56781802e5fad1a65d6a5a611e1e0eda417444905ee79a7277fc9913"
_METADATA = "7bfed9ebaa0f1cc0a13acab63605280dd9b1a6055eb9ab106be82763914d0952"


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load only the reviewed Stacking parser and four count adapters with guarded runtime boundaries."""
    path = _ROOT / "stacking.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review Stacking parser and count validators before extracting definitions")
    functions = {node.lineno: node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef)}
    selected: list[ast.stmt] = [functions[line] for line in (1397, 1628, 1640, 1654, 1694)]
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
