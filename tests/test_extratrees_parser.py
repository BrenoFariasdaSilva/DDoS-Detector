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
