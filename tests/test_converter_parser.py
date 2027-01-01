"""Characterize the fixed converter CLI before extracting an import-safe builder."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from typing import Any, Optional
from unittest.mock import Mock

import pytest

from Scripts.parser_metadata import snapshot
from utils.oom_policy import add_oom_recovery_arguments

# Exact pre-extraction source at 40e89922. Replace the adapter with the
# shared builder during integration. Never execute a changed source slice.
_SOURCE = "9ea4f5bcf58ae71d6927e20aad05b97bfd2fda66ae95ee1d8b35af6e164a64be"
_METADATA = "afc98620ee5b350b28354502c48cdd639adcb055cfa0cca0fbf8b9293e0f046e"


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Isolate declarations and policy from imports, setup, I/O and notification calls."""
    path = Path(__file__).resolve().parents[1] / "dataset_converter.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review converter extraction before running characterization")
    functions = {n.name: n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef)}
    parse = functions["parse_cli_arguments"].body[1]
    main = functions["main"].body[1]
    assert isinstance(parse, ast.Try) and isinstance(main, ast.Try)
    assert ast.unparse(parse.body[13]) == "cli_args = parser.parse_args()"
    monkeypatch.setattr(sys, "argv", [path.name])
    scope: dict[str, Any] = {
        "__file__": str(path),
        "argparse": argparse,
        "Optional": Optional,
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "initialize_defaults": Mock(),
        "set_runtime_process_name": Mock(),
    }
    declarations = [*parse.body[1:13], functions["resolve_low_memory"]]
    exec(compile(ast.Module(body=declarations, type_ignores=[]), str(path), "exec"), scope)
    scope["bootstrap"] = compile(ast.Module(body=main.body[2:6], type_ignores=[]), str(path), "exec")
    scope["overrides"] = compile(ast.Module(body=[parse.body[14], main.body[16]], type_ignores=[]), str(path), "exec")
    return scope


def test_converter_contract(harness: dict[str, Any]) -> None:
    """Bind all 22 actions and 27 spellings, including suppressed provenance fields."""
    parser = harness["parser"]
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    assert len(parser._actions) == 22
    assert sum(len(action.option_strings) for action in parser._actions) == 27
    defaults = vars(parser.parse_args([]))
    assert len(defaults) == 16
    for key in ("low_memory", "no_low_memory", "verbose"):
        assert defaults.pop(key) is False
    assert all(value is None for value in defaults.values())


@pytest.mark.parametrize(
    "options, expected",
    [([], None), (["-f", "txt,csv"], "txt,csv"), (["--output-file-formats", "parquet", "--formats", "csv"], "parquet")],
)
def test_conversion_overrides(harness: dict[str, Any], options: list[str], expected: str | None) -> None:
    """Keep explicit output formats ahead of aliases and forward the process title verbatim."""
    args = harness["parser"].parse_args(
        ["-v", "-i", "input path", "-o", "export", "--process-name=worker one", "--input-file-formats=csv", *options]
    )
    assert (args.input, args.output, args.verbose, args.input_file_formats) == ("input path", "export", True, "csv")
    harness.update(args=args, cli_args=args)
    exec(harness["overrides"], harness)
    harness["set_runtime_process_name"].assert_called_once_with("worker one", script_path=harness["__file__"])
    assert harness["output_formats"] == expected


def test_memory_conflict(harness: dict[str, Any]) -> None:
    """Verify that resolution rejects opposing switches after parsing and respects boolean YAML."""
    parse = harness["parser"].parse_args
    resolve = harness["resolve_low_memory"]
    enabled = {"dataset_converter": {"low_memory": True}}
    assert resolve(parse([]), enabled) is True
    assert resolve(parse([]), {"dataset_converter": {"low_memory": "true"}}) is False
    assert resolve(parse(["--no-low-memory"]), enabled) is False
    assert resolve(parse(["--low-memory"]), {}) is True
    with pytest.raises(ValueError, match="Conflicting CLI options"):
        resolve(parse(["--low-memory", "--no-low-memory"]), {})


@pytest.mark.parametrize("options, expected", [([], "config.yaml"), (["--config=a", "--conf", "b c.yml"], "b c.yml")])
def test_early_config(harness: dict[str, Any], options: list[str], expected: str) -> None:
    """Keep discovery, abbreviation and repeated file selection aligned before loading anything."""
    sys.argv.extend(["--verbose", *options])
    exec(harness["bootstrap"], harness)
    harness["initialize_defaults"].assert_called_once_with(expected)
    assert (harness["parser"].parse_args().config or "config.yaml") == expected


@pytest.mark.parametrize("flag, status", [("-h", 0), ("--help", 0), ("--unknown", 2), ("--input", 2), ("--in", 2)])
def test_parser_exits(harness: dict[str, Any], capsys: pytest.CaptureFixture[str], flag: str, status: int) -> None:
    """Preserve help, malformed option and ambiguous abbreviation exit codes and streams."""
    parser = harness["parser"]
    with pytest.raises(SystemExit) as result:
        parser.parse_args([flag])
    assert result.value.code == status
    output = capsys.readouterr()
    if status:
        assert not output.out and "error:" in output.err
    else:
        assert not output.err and output.out == parser.format_help()
