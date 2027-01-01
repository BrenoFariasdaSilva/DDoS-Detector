"""Pin the search parser and scheduling rules without importing the optimizer."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from typing import Any

import pytest

from Scripts.parser_metadata import snapshot
from utils import hpo_controls
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "6a6c7c9c232b30e255125a432f8afe111c5bccbf3df8f3c29a246aebbd8a3df9"
_METADATA = "98c55be05e70669092f9a5e186edab41e037057667f55f179e0e863f590bdd0d"


@pytest.fixture
def search_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """Load only the reviewed builder and supply its three offline dependencies."""
    path = Path(__file__).resolve().parents[1] / "hyperparameters_optimization.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review optimizer declarations before extracting the builder")
    (factory,) = [n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef) and n.name == "build_cli_parser"]
    monkeypatch.setattr(sys, "argv", [path.name])
    scope: dict[str, Any] = {
        "argparse": argparse,
        "hpo_controls": hpo_controls,
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
    }
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(path), "exec"), scope)
    return scope["build_cli_parser"]()


def test_search_contract(search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve exact action metadata, default suppression and native help streams."""
    assert sha256(snapshot(search_parser).encode()).hexdigest() == _METADATA
    assert len(search_parser._actions) == 44
    assert sum(len(action.option_strings) for action in search_parser._actions) == 60
    defaults = vars(search_parser.parse_args([]))
    assert "target_column" not in defaults and all(value is None for value in defaults.values())
    assert hpo_controls.controls({}, []) is None
    for flag in ("-h", "--help"):
        with pytest.raises(SystemExit) as error:
            search_parser.parse_args([flag])
        assert error.value.code == 0
        out, err = capsys.readouterr()
        assert out == search_parser.format_help() and not err


def test_search_overrides(search_parser: argparse.ArgumentParser) -> None:
    """Keep repeated identical targets, alias order and explicit false values."""
    args = search_parser.parse_args(
        [
            "--target-column=Class",
            "--target-column",
            "Class",
            "--n-jobs=1",
            "--n_jobs=3",
            "--low_memory",
            "--no-low-memory",
            "--no-verbose",
            "--results_dir",
            "search results",
        ]
    )
    assert (args.target_column, args.n_jobs, args.results_dir) == ("Class", 3, "search results")
    assert args.low_memory is False and args.verbose is False


def test_search_budgets(search_parser: argparse.ArgumentParser) -> None:
    """Merge explicit classifier limits over normalized profile keys and preserve other models."""
    args = search_parser.parse_args(
        [
            "--classifier-cpu-budget=-2",
            "--classifier-workers=-1",
            "--classifier-memory-budget-mb=512",
            "--classifier-threads-by-model=rf=2",
            "--trial-workers-by-model=rf=3",
            "--trial-workers-by-model=SVM=1",
            "--no-adaptive-trials",
            "--adaptive-trials",
        ]
    )
    execution = {"classifier_threads_by_model": {"Random Forest": 1, "SVM": 2}}
    hpo_controls.apply_overrides(execution, args)
    assert hpo_controls.controls(
        {"hyperparameters_optimization": {"execution": execution}}, ["Random Forest", "SVM"]
    ) == {
        "classifier_cpu_budget": -2,
        "classifier_workers": -1,
        "classifier_threads": -1,
        "classifier_memory_budget_mb": 512,
        "classifier_threads_by_model": {"Random Forest": 2, "SVM": 2},
        "trial_workers_by_model": {"Random Forest": 3, "SVM": 1},
        "adaptive_trials": True,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["--target-column=A", "--target-column=B"],
        ["--classifier-workers=0"],
        ["--classifier-threads=-2"],
        ["--classifier-memory-budget-mb=-1"],
        ["--classifier-cpu-budget=-3"],
        ["--trial-workers-by-model=rf=0"],
        ["--classifier-threads-by-model=rf"],
        ["--unknown"],
    ],
)
def test_invalid_search(
    argv: list[str], search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject invalid tokens before resolving runtime configuration."""
    with pytest.raises(SystemExit) as error:
        search_parser.parse_args(argv)
    assert error.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "error:" in err


def test_duplicate_search_model(search_parser: argparse.ArgumentParser) -> None:
    """Reject duplicate model aliases at configuration merge after preserving both occurrences."""
    args = search_parser.parse_args(["--trial-workers-by-model=rf=2", "--trial-workers-by-model=Random Forest=3"])
    assert len(args.trial_workers_by_model) == 2
    with pytest.raises(ValueError, match="Duplicate trial_workers_by_model"):
        hpo_controls.apply_overrides({}, args)
