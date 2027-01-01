"""Characterize PCA argument parsing and option precedence without importing the worker."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from Scripts.parser_metadata import snapshot
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "e4489fac1c1dff81a3033d99a57dd982168cd1640d0b6e379005a177e769201c"
_STRUCTURE = "47055bc3ac91b1ec000cb0e940e22610e841d8125a9a5ce22b583679eef11d2c"


@pytest.fixture
def projection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load reviewed configuration functions with isolated paths, restored argv and inert runtime boundaries."""
    source = Path(__file__).resolve().parents[1] / "pca.py"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review PCA parser and configuration functions before extraction")
    functions = {node.lineno: node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef)}
    lines = (308, 376, 401, 518, 538, 589, 616, 643, 670, 695, 752, 779, 806, 845, 882, 920)
    selected: list[ast.stmt] = [functions[line] for line in lines]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [source.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Keep the real parser for declaration and stream comparisons."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    scope: dict[str, Any] = {
        "__file__": str(tmp_path / source.name),
        "argparse": SimpleNamespace(ArgumentParser=record),
        "Any": Any,
        "Path": Path,
        "yaml": yaml,
        "configuration": configuration,
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "set_runtime_process_name": Mock(),
        "selection_training": SimpleNamespace(configure=Mock()),
        "send_exception_via_telegram": Mock(),
        "captured": captured,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), source.name, "exec"), scope)
    return SimpleNamespace(**scope)


def test_pca_contract(projection: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin structural metadata with a temporary named delegate while keeping anonymous converters unsupported."""
    cli = projection.parse_cli_args()
    parser = projection.captured[0]
    assert len(parser._actions) == 33
    assert sum(len(action.option_strings) for action in parser._actions) == 34
    assert len(cli) == 24 and all(value is None for value in cli.values())
    assert "process_name" not in cli and "provenance_enabled" not in cli
    projection.set_runtime_process_name.assert_called_once_with(None, script_path=projection.__file__)
    projection.send_exception_via_telegram.assert_not_called()
    action = parser._option_string_actions["--caching_enabled"]
    convert = action.type
    with pytest.raises(ValueError, match="stable named parser binding"):
        snapshot(parser)

    def cache_switch(value: str) -> bool:
        """Delegate to the original caching converter solely for this test's structural comparison."""
        return convert(value)

    with monkeypatch.context() as isolated:
        isolated.setattr(action, "type", cache_switch)
        # Pytest may qualify this test module with its package under importlib mode.
        structure = snapshot(parser).replace(f"{__name__}.test_pca_contract.", "test_pca_parser.test_pca_contract.")
    assert action.type is convert
    assert sha256(structure.encode()).hexdigest() == _STRUCTURE


@pytest.mark.parametrize("value", ["1", "TRUE", "Yes", "Y", "0", "false", " true ", "unexpected", ""])
def test_pca_cache_switch(projection: SimpleNamespace, value: str) -> None:
    """Exercise the real converter, including case folding and untrimmed or unrecognized false values."""
    sys.argv.append(f"--caching_enabled={value}")
    assert projection.parse_cli_args()["caching_enabled"] is (value in {"1", "TRUE", "Yes", "Y"})


@pytest.mark.parametrize(
    "argv, code",
    [
        (["-h"], 0),
        (["--config=missing.yaml", "--help"], 0),
        (["--dataset-path=sample.csv"], 2),
        (["--n_components=bad"], 2),
        (["--no-scale_data=false"], 2),
        (["--n_folds"], 2),
        (["--boot-recovery=unknown"], 2),
        (["--auto-restart-on-oom", "--no-auto-restart-on-oom"], 2),
        (["--enable-provenance", "--disable-provenance"], 2),
    ],
)
def test_pca_streams(
    projection: SimpleNamespace, argv: list[str], code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit on help or malformed input before naming, notification and configuration resolution."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as stopped:
        projection.get_config()
    assert stopped.value.code == code
    out, err = capsys.readouterr()
    if code:
        assert not out and "error:" in err
    else:
        assert not err and out == projection.captured[0].format_help()
    projection.set_runtime_process_name.assert_not_called()
    projection.selection_training.configure.assert_not_called()
    projection.send_exception_via_telegram.assert_not_called()
