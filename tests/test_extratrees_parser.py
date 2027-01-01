"""Characterize Extra Trees arguments and configuration without importing the selector."""

import argparse
import ast
from hashlib import sha256
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import pytest
import yaml

from Scripts.parser_metadata import snapshot
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "849d48005ff07ebffcef223bd8a5e74471638af8eec04f2d77c00d68e0e397ec"
_METADATA = "95ffe365271aee13a15cacff657b44551fa00fdf049f14013831833f8e979d28"


@pytest.fixture
def selector(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Isolate reviewed functions in a temporary working directory with restored argv and mocked runtime calls."""
    source = Path(__file__).resolve().parents[1] / "extratrees.py"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review Extra Trees parser and configuration functions before extraction")
    body = ast.parse(data).body
    functions = {node.lineno: node for node in body if isinstance(node, ast.FunctionDef)}
    lines = (179, 213, 230, 242, 324, 379, 396, 423, 439, 451)
    selected: list[ast.stmt] = [functions[line] for line in lines]
    (columns,) = [
        n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "DEFAULT_RESULTS_CSV_COLUMNS"
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [source.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Retain each real parser for metadata and output comparisons."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    scope: dict[str, Any] = {
        "__file__": source.name,
        "argparse": SimpleNamespace(ArgumentParser=record, Namespace=argparse.Namespace),
        "Any": Any,
        "Optional": Optional,
        "Path": Path,
        "math": math,
        "yaml": yaml,
        "configuration": configuration,
        "DEFAULT_RESULTS_CSV_COLUMNS": ast.literal_eval(columns.value),
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "set_runtime_process_name": Mock(),
        "selection_training": SimpleNamespace(configure=Mock()),
        "captured": captured,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), source.name, "exec"), scope)
    return SimpleNamespace(**scope)


def test_selector_contract(selector: SimpleNamespace) -> None:
    """Pin ordered actions, aliases, conflicts and suppressed defaults including shared recovery settings."""
    args = selector.parse_cli_args()
    parser = selector.captured[0]
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    assert len(parser._actions) == 27
    assert sum(len(action.option_strings) for action in parser._actions) == 30
    assert {k: v for k, v in vars(args).items() if v is not None} == {
        "combined_files": False,
        "disable_cv": False,
        "verbose": False,
    }
    assert not hasattr(args, "provenance_enabled")
    assert selector.build_cli_overrides(args) == {}
    assert selector.get_config(args) == selector.get_default_config()
    selector.set_runtime_process_name.assert_called_once_with(None, script_path="extratrees.py")


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_selector_help(selector: SimpleNamespace, flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Return native help on stdout before naming or reading a missing configuration."""
    sys.argv.extend(["--config=missing.yaml", flag])
    with pytest.raises(SystemExit) as stopped:
        selector.parse_cli_args()
    assert stopped.value.code == 0
    assert capsys.readouterr() == (selector.captured[0].format_help(), "")
    selector.set_runtime_process_name.assert_not_called()


@pytest.mark.parametrize(
    "argv",
    [
        ["--unknown"],
        ["--config"],
        ["--n-estimators=invalid"],
        ["--auto-restart-on-oom", "--no-auto-restart-on-oom"],
        ["--enable-provenance", "--disable-provenance"],
    ],
)
def test_selector_rejection(selector: SimpleNamespace, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """Reject malformed arguments and conflicting recovery switches on stderr before naming."""
    sys.argv.extend(argv)
    with pytest.raises(SystemExit) as stopped:
        selector.parse_cli_args()
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "error:" in err
    selector.set_runtime_process_name.assert_not_called()


def test_selector_profile(selector: SimpleNamespace) -> None:
    """Prefer local YAML over the example and keep scoped false values when switches are omitted."""
    args = selector.parse_cli_args()
    with Path("config.yaml.example").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({"execution": {"dataset_path": "example.csv"}}, stream)
    assert selector.get_config(args)["execution"]["dataset_path"] == "example.csv"
    profile = {
        "execution": {"dataset_path": "local.csv", "verbose": True, "combined_files": True},
        "dataset": {"random_state": 17},
        "extra_trees": {"execution": {"verbose": False}, "dataset": {"random_state": 0}},
    }
    with Path("config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(profile, stream)
    config = selector.get_config(args)
    assert config["execution"] == {
        "dataset_path": "local.csv",
        "combined_files": True,
        "low_memory": False,
        "verbose": False,
    }
    assert config["dataset"] == {"test_size": 0.2, "random_state": 0}


def test_selector_overrides(selector: SimpleNamespace) -> None:
    """Apply explicit options over scoped YAML while keeping recovery and naming outside selector overrides."""
    profile = {
        "extra_trees": {
            "execution": {"dataset_path": "old.csv", "combined_files": False},
            "dataset": {"random_state": 8},
            "model": {"random_state": 9, "criterion": "entropy"},
        }
    }
    with Path("profile one.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(profile, stream)
    sys.argv.extend(
        [
            "--config=profile one.yaml",
            "--target-column=Attack Type",
            "--process-name=selector one",
            "--dataset-path=first",
            "--dataset_path=all files",
            "--combined-files",
            "--verbose",
            "--n-features-to-select=7",
            "--n-estimators=50",
            "--random-state=0",
            "--n-jobs=-2",
            "--cv-folds=3",
            "--disable-cv",
            "--results_dir=first",
            "--results-dir=export folder",
            "--results-filename=scores.csv",
            "--results-csv-columns=selected, ,feature_name, extra_trees_importance,importance_rank,",
            "--no-auto-restart-on-oom",
            "--oom-restart-delay=0",
        ]
    )
    args = selector.parse_cli_args()
    selector.set_runtime_process_name.assert_called_once_with("selector one", script_path="extratrees.py")
    assert args.auto_restart_on_oom is False and args.oom_restart_delay == 0
    overrides = selector.build_cli_overrides(args)
    assert overrides == {
        "execution": {"dataset_path": "all files", "combined_files": True, "verbose": True},
        "dataset": {"random_state": 0},
        "extra_trees": {
            "selection": {"n_features_to_select": 7},
            "model": {"n_estimators": 50, "random_state": 0, "n_jobs": -2},
            "cross_validation": {"n_folds": 3, "enabled": False},
            "export": {
                "results_dir": "export folder",
                "results_filename": "scores.csv",
                "results_csv_columns": ["selected", "feature_name", "extra_trees_importance", "importance_rank"],
            },
        },
    }
    config = selector.get_config(args)
    selector.selection_training.configure.assert_called_once_with(config, "Attack Type")
    assert config["dataset"]["random_state"] == 0
    assert config["execution"] == {**overrides["execution"], "low_memory": False}
    for key, values in overrides["extra_trees"].items():
        assert config["extra_trees"][key] == (
            {**values, "criterion": "entropy", "max_features": "sqrt"} if key == "model" else values
        )


@pytest.mark.parametrize(
    "option, message",
    [
        ("--n-jobs=0", "n_jobs must be a non-zero integer"),
        ("--n-estimators=0", "n_estimators must be an integer greater than or equal to 1"),
        ("--cv-folds=0", "n_folds must be an integer greater than or equal to 1"),
        ("--results-csv-columns=", "results_csv_columns must be a non-empty list"),
    ],
)
def test_selector_invalid_override(selector: SimpleNamespace, option: str, message: str) -> None:
    """Retain explicit zero or empty headers until configuration validation rejects them."""
    sys.argv.append(option)
    args = selector.parse_cli_args()
    assert selector.build_cli_overrides(args)
    with pytest.raises(ValueError, match=message):
        selector.get_config(args)


def test_selector_guidance(
    selector: SimpleNamespace, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Render all spellings twice without accessing live settings, writing files or changing the title."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_extratrees import selector_notes

    selector.parse_cli_args()
    parser = selector.captured[0]
    expected = snapshot(parser)
    assert sha256(expected.encode()).hexdigest() == _METADATA
    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", Mock(side_effect=AssertionError("unexpected file access")))
        isolated.setattr("builtins.open", Mock(side_effect=AssertionError("unexpected file access")))
        notes = selector_notes()
        assert len(notes) == 27
        page = render_arguments(parser, expected, notes)
        assert page == render_arguments(parser, expected, selector_notes())
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
    selector.set_runtime_process_name.assert_called_once_with(None, script_path="extratrees.py")
    selector.selection_training.configure.assert_not_called()
    words = page.replace(",", " ").split()
    for action in parser._actions:
        for flag in action.option_strings:
            assert flag in words
    for detail in (
        "including config.yaml.example, disables OOM supervision",
        "extra_trees.oom_recovery.enabled",
        "extra_trees.process_name or extratrees.process_name",
        "extra_trees.execution.dataset_path or execution.dataset_path",
        "extra_trees.dataset.target_column or dataset.target_column",
        "extra_trees.dataset.random_state or dataset.random_state, plus extra_trees.model.random_state",
        "Zero is explicit",
        "Export the full ranking",
        "smallest training class size",
        "Skip diagnostics below two effective folds",
        "Final fitting and holdout evaluation still run",
        "CSV parent or combined input directory",
        "Training-v1/<24-character digest of the input basename>/",
        f"Default: {', '.join(selector.DEFAULT_RESULTS_CSV_COLUMNS)}",
        "feature_name, extra_trees_importance, importance_rank and selected",
        "Insert missing hardware after elapsed_time_s or append it if absent",
        "Duplicate hardware aliases fail",
        "logs progress regardless of this value",
    ):
        assert detail in page


def test_selector_guidance_drift(selector: SimpleNamespace) -> None:
    """Reject every single omission, duplicate coverage and an unreviewed alias change."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_extratrees import selector_notes

    selector.parse_cli_args()
    parser = selector.captured[0]
    expected = snapshot(parser)
    notes = selector_notes()
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
    with pytest.raises(ValueError, match="duplicate argument note"):
        render_arguments(parser, expected, (*notes, notes[0]))
    parser._option_string_actions["--dataset-path"].option_strings.remove("--dataset_path")
    with pytest.raises(ValueError, match="parser metadata differs"):
        render_arguments(parser, expected, notes)
