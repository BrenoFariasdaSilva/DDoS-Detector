"""Characterize genetic feature search discovery without importing the training script."""

import argparse
import ast
import os
from hashlib import sha256
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from Scripts.parser_metadata import snapshot
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "7e90a713aef95ee27f8929ea7d6b6757a8d1217e90e096aa0e9cccf7b1de36bb"
_METADATA = "4796dbdc6c9e3b20c88d82ea65d1923ec4b05209385e07a08ce9c8da0ad85674"


@pytest.fixture
def feature_search(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load only reviewed parser and configuration functions, replacing operational boundaries."""
    source = Path(__file__).resolve().parents[1] / "genetic_algorithm.py"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review genetic search source before extracting parser declarations")
    lines = (65, 270, 367, 451, 498, 548, 586, 603, 635, 676, 756, 788)
    functions = {node.lineno: node for node in ast.walk(ast.parse(data)) if isinstance(node, ast.FunctionDef)}
    selected: list[ast.stmt] = [functions[line] for line in lines]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [source.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Retain the actual full parser while leaving parse_args and its error handling intact."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    scope: dict[str, Any] = {
        "__file__": source.name,
        "argparse": SimpleNamespace(
            ArgumentParser=record, RawDescriptionHelpFormatter=argparse.RawDescriptionHelpFormatter
        ),
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "configuration": configuration,
        "selection_training": SimpleNamespace(configure=Mock()),
        "verify_filepath_exists": os.path.exists,
        "set_runtime_process_name": Mock(),
        "send_exception_via_telegram": Mock(side_effect=AssertionError("unexpected notification")),
        "dotenv_values": Mock(return_value={"FIXTURE": "yes"}),
        "yaml": yaml,
        "pickle": pickle,
        "captured": captured,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), source.name, "exec"), scope)
    return SimpleNamespace(**scope)


def test_feature_search_parser(feature_search: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """Pin registration order, formatter, action spellings, default sentinels and native streams."""
    args = feature_search.parse_cli_args()
    parser = feature_search.captured[0]
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    assert parser.formatter_class is argparse.RawDescriptionHelpFormatter
    assert len(parser._actions) == 43
    assert sum(len(action.option_strings) for action in parser._actions) == 44
    assert all(value is None or value is False for value in vars(args).values())
    feature_search.set_runtime_process_name.assert_called_once_with(None, script_path="genetic_algorithm.py")
    for flag in ("-h", "--help"):
        sys.argv[1:] = [flag]
        with pytest.raises(SystemExit) as result:
            feature_search.parse_cli_args()
        assert result.value.code == 0
        assert capsys.readouterr() == (parser.format_help(), "")
    feature_search.set_runtime_process_name.assert_called_once()
    feature_search.send_exception_via_telegram.assert_not_called()
