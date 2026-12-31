"""Freeze the evaluation CLI before moving help ahead of operational imports."""

import argparse
import ast
from pathlib import Path

import pytest

from utils.oom_policy import add_oom_recovery_arguments


@pytest.fixture
def parser() -> argparse.ArgumentParser:
    """Read only literal declarations from configure_baseline without importing main.

    Refuse changes to the constructor, registration shape or parse boundary.
    Delegate shared switches to the same lightweight builder as the script.
    Replace this source adapter with the offline factory once extracted.
    """
    source = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(source.read_bytes())
    (configure,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "configure_baseline"]
    doc, state, constructor, *options, shared, parse = configure.body[:8]
    assert isinstance(doc, ast.Expr) and ast.get_docstring(configure)
    assert isinstance(state, ast.Global)
    assert isinstance(constructor, ast.Assign) and isinstance(constructor.value, ast.Call)
    call = constructor.value
    assert [ast.unparse(t) for t in constructor.targets] == ["parser"]
    assert ast.unparse(call.func) == "argparse.ArgumentParser" and not call.args
    assert [kw.arg for kw in call.keywords] == ["description", "allow_abbrev"]
    cli = argparse.ArgumentParser(
        prog="main.py",
        description=ast.literal_eval(call.keywords[0].value),
        allow_abbrev=ast.literal_eval(call.keywords[1].value),
    )
    for statement in options:
        assert isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        option = statement.value
        assert ast.unparse(option.func) == "parser.add_argument" and len(option.args) == 1
        assert [kw.arg for kw in option.keywords] == ["help"]
        cli.add_argument(ast.literal_eval(option.args[0]), help=ast.literal_eval(option.keywords[0].value))
    assert ast.unparse(shared) == "add_oom_recovery_arguments(parser)"
    assert ast.unparse(parse) == "args = parser.parse_args(argv)"
    add_oom_recovery_arguments(cli)
    return cli


def test_default_namespace(parser: argparse.ArgumentParser) -> None:
    """Keep unset overrides distinct from suppressed provenance fields and explicit false."""
    assert vars(parser.parse_args([])) == {
        "process_name": None,
        "config": None,
        "target_column": None,
        "boot_recovery": None,
        "auto_restart_on_oom": None,
        "oom_max_restart_attempts": None,
        "oom_restart_delay": None,
        "oom_restart_backoff_factor": None,
        "oom_restart_max_delay": None,
    }
