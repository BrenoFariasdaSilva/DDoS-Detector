"""Pin cache declarations and override behavior without importing the Stacking entry point."""

import argparse
from functools import partial
from hashlib import sha256
from typing import Any
from unittest.mock import Mock

import pytest

from Scripts.parser_metadata import snapshot
from utils.stacking import cli_config

_PIPELINE = "f9fe812810de22b0b6c17749de7d21cef69ad29767513c799e26c998857943e9"
_RERUN = "--rerun-cached-experiments"
_CAP = "--max-cached-experiments"


def _reruns(value: Any, source: str = _RERUN) -> int:
    """Bind the real persisted-count validator to the same strict integer parser used by Stacking."""
    from utils.stacking import run_configuration

    parse = partial(
        run_configuration.parse_persisted_experiment_run_value,
        validate_experiment_runs=cli_config.validate_experiment_runs,
    )
    return run_configuration.validate_cached_rerun_count(value, source, parse_persisted_experiment_run_value=parse)


def _parser() -> argparse.ArgumentParser:
    """Register all pipeline flags with production validation and separate labels for each cache count."""
    parser = argparse.ArgumentParser(prog="stacking.py")
    cli_config.register_pipeline_options(parser, _reruns, partial(_reruns, source=_CAP))
    return parser


def test_cache_registration_order() -> None:
    """Bind action order, grouping, help and defaults independently of the entry point's injected callbacks."""
    parser = argparse.ArgumentParser(prog="stacking.py")
    cli_config.register_pipeline_options(parser, int, int)
    assert cli_config.register_pipeline_options.__qualname__ == "register_pipeline_options"
    assert len(parser._actions) == 77
    assert sum(len(action.option_strings) for action in parser._actions) == 79
    assert sha256(snapshot(parser).encode()).hexdigest() == _PIPELINE
    parser.set_defaults(cache_recovery_format="csv")
    assert sha256(snapshot(parser).encode()).hexdigest() != _PIPELINE


@pytest.mark.parametrize(
    "argv, recovery, report, count, limit",
    [
        ([], False, "summary", 4, 9),
        ([_RERUN], False, "summary", 1, 9),
        (["--cache-recovery-only", "--cache-recovery-format=json"], True, "json", 4, 9),
        (["--cache-recovery-format=csv", _RERUN, "2", _RERUN, "+3", _CAP, "5"], False, "csv", 3, 5),
    ],
)
def test_cache_overlay(argv: list[str], recovery: bool, report: str, count: int, limit: int) -> None:
    """Omitted counts retain YAML values, but the parser's summary format replaces YAML even when omitted."""
    args = _parser().parse_args(argv)
    config: dict[str, Any] = {
        "execution": {"cache_recovery_only": False, "cache_recovery_format": "json"},
        "stacking": {"rerun_cached_experiments": 4, "max_cached_experiments": 9},
    }
    assert args.cache_recovery_only is (True if recovery else None)
    assert args.cache_statistics_only is False and args.prune_completed_models is None
    cli_config.apply_execution_overrides(config, args)
    unused = Mock(side_effect=AssertionError("unexpected non-cache validation"))
    cli_config.apply_resource_and_cache_overrides(config, args, unused, unused, _reruns, unused, unused)
    assert config["execution"]["cache_recovery_only"] is recovery
    assert config["execution"]["cache_recovery_format"] == report
    assert config["stacking"]["rerun_cached_experiments"] == count
    assert config["stacking"]["max_cached_experiments"] == limit


@pytest.mark.parametrize("flag", [_RERUN, _CAP])
def test_cache_validator_binding(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Only the selected validator sees explicit text, and the bare rerun constant bypasses both."""
    parser = argparse.ArgumentParser(prog="stacking.py")
    reject = Mock(side_effect=argparse.ArgumentTypeError("rejected count"))
    other = Mock(side_effect=AssertionError("wrong cache validator"))
    validators = (reject, other) if flag == _RERUN else (other, reject)
    cli_config.register_pipeline_options(parser, *validators)
    assert parser.parse_args([_RERUN]).rerun_cached_experiments == 1
    reject.assert_not_called()
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args([flag, "8"])
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(f"stacking.py: error: argument {flag}: rejected count\n")
    reject.assert_called_once_with("8")
    other.assert_not_called()


@pytest.mark.parametrize(
    "argv, error",
    [
        ([_RERUN, "0", _CAP, "-1"], f"{_RERUN}: {_RERUN} must be a positive integer"),
        ([_CAP, "1.5", _RERUN, "bad"], f"{_CAP}: {_CAP} must be a positive integer"),
        ([_CAP], f"{_CAP}: expected one argument"),
        (
            ["--cache-recovery-format=text"],
            "--cache-recovery-format: invalid choice: 'text' (choose from summary, json, csv)",
        ),
        (
            ["--prune-completed-models=delete"],
            "--prune-completed-models: invalid choice: 'delete' (choose from preview, apply)",
        ),
        (
            ["--cache-statistics-only", "--prune-completed-models=preview"],
            "--prune-completed-models: not allowed with argument --cache-statistics-only",
        ),
        (
            ["--prune-completed-models=apply", "--cache-statistics-only"],
            "--cache-statistics-only: not allowed with argument --prune-completed-models",
        ),
    ],
)
def test_cache_errors(argv: list[str], error: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve the first offending flag and native diagnostic before any maintenance can run."""
    with pytest.raises(SystemExit) as stopped:
        _parser().parse_args(argv)
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert not out and err.endswith(f"stacking.py: error: argument {error}\n")


@pytest.mark.parametrize("mode", ["preview", "apply"])
def test_cache_maintenance_modes(mode: str) -> None:
    """Keep both pruning modes independent of model retention while accepting a statistics request alone."""
    parser = _parser()
    prune = parser.parse_args(["--prune-completed-models", mode, "--keep-trained-models"])
    assert prune.prune_completed_models == mode and prune.keep_trained_models is True
    assert prune.cache_statistics_only is False
    stats = parser.parse_args(["--cache-statistics-only"])
    assert stats.cache_statistics_only is True and stats.prune_completed_models is None
