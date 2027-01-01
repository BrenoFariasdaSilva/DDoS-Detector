"""Characterize descriptor parsing and configuration before any operational imports."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

from Scripts.parser_metadata import snapshot
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "5d15d7ce4a934ddf391f2e7a5f6124732427fa05d0dbc784218f95dce7cc0203"
_METADATA = "ebd21c64f5f8fccdc3a38c03365c9aee62e40c0d4d2b0cc54812511184d0d9b2"


@pytest.fixture
def descriptor(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load reviewed functions and only the three startup statements before runtime initialization."""
    path = Path(__file__).resolve().parents[1] / "dataset_descriptor.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review descriptor declarations and startup before extracting code")
    body = ast.parse(data).body
    functions = {n.name: n for n in body if isinstance(n, ast.FunctionDef)}
    (defaults,) = [n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "TSNE_DEFAULTS"]
    startup = functions["main"].body[2]
    assert isinstance(startup, ast.Try)
    monkeypatch.setattr(sys, "argv", [path.name])
    parser = argparse.ArgumentParser(add_help=False)
    scope: dict[str, Any] = {
        "__file__": str(path),
        "argparse": SimpleNamespace(ArgumentParser=Mock(return_value=parser)),
        "configuration": configuration,
        "TSNE_DEFAULTS": ast.literal_eval(defaults.value),
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "set_runtime_process_name": Mock(),
        "load_config_file": Mock(return_value={"dataset_descriptor": {"round_decimals": 2, "tsne_jobs": 3}}),
    }
    names = ("parse_cli_args", "get_default_config", "deep_merge_dicts", "get_config")
    definitions = ast.Module(body=[functions[name] for name in names], type_ignores=[])
    exec(compile(definitions, str(path), "exec"), scope)
    scope["startup"] = compile(ast.Module(body=startup.body[:3], type_ignores=[]), str(path), "exec")
    return scope


def test_descriptor_contract(descriptor: dict[str, Any]) -> None:
    """Bind every declaration, suppressed default and group without adding native parser help."""
    assert descriptor["parse_cli_args"]([]) == {"config": "config.yaml"}
    factory = descriptor["argparse"].ArgumentParser
    factory.assert_called_once_with(add_help=False)
    parser = factory.return_value
    assert len(parser._actions) == sum(len(action.option_strings) for action in parser._actions) == 42
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "flag",
    [
        "include_preprocessing_metrics",
        "include_data_augmentation_info",
        "generate_table_image",
        "dropna_before_analysis",
        "compute_class_distribution",
        "compute_feature_statistics",
        "dataset-tsne",
    ],
)
def test_descriptor_pairs(descriptor: dict[str, Any], flag: str, enabled: bool) -> None:
    """Keep explicit false values and apply the last occurrence for nonexclusive pairs."""
    flags = [f"--no-{flag}", f"--{flag}"]
    result = descriptor["parse_cli_args"](flags if enabled else flags[::-1])
    assert result == {"config": "config.yaml", flag.replace("-", "_"): enabled}


@pytest.mark.parametrize(
    "argv",
    [["--low-memory", "--no-low-memory"], ["--tsne"], ["--tsne-jobs=bad"], ["--config"]],
)
def test_descriptor_errors(descriptor: dict[str, Any], argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """Reject conflicts, ambiguous prefixes, invalid integers and missing values before naming."""
    with pytest.raises(SystemExit) as error:
        descriptor["parse_cli_args"](argv)
    assert error.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out and "error:" in streams.err
    descriptor["set_runtime_process_name"].assert_not_called()


def test_descriptor_startup(descriptor: dict[str, Any]) -> None:
    """Exercise file selection, overrides, discarded tokens and both title requests without analysis."""
    sys.argv.extend(
        [
            "--unknown",
            "ignored",
            "--config",
            "first",
            "--conf=profile one.yml",
            "--process-name=sample one",
            "--no-low-memory",
            "--round_decimals=0",
            "--batch_threshold_gb=1.5",
            "--descriptor-memory-mb=512",
            "--tsne-max-samples=4096",
            "--tsne-max-iter=500",
            "--tsne-heartbeat-seconds=4",
            "--tsne-variability-percent=98.25",
            "--retry-skipped",
            "--tsne-drop-empty-columns",
        ]
    )
    exec(descriptor["startup"], descriptor)
    expected = {
        "low_memory": False,
        "round_decimals": 0,
        "batch_threshold_gb": 1.5,
        "descriptor_memory_mb": 512,
        "tsne_max_samples": 4096,
        "tsne_max_iter": 500,
        "tsne_heartbeat_seconds": 4,
        "tsne_variability_percent": 98.25,
        "retry_skipped": True,
        "tsne_drop_empty_columns": True,
    }
    assert descriptor["cli_args_dict"] == {"config": "profile one.yml", **expected}
    descriptor["load_config_file"].assert_called_once_with("profile one.yml")
    config = descriptor["config"]
    assert config["dataset_descriptor"] == {
        **descriptor["get_default_config"]()["dataset_descriptor"],
        "tsne_jobs": 3,
        **expected,
    }
    path = descriptor["__file__"]
    assert descriptor["set_runtime_process_name"].call_args_list == [
        call("sample one", script_path=path),
        call(None, script_path=path, config=config),
    ]
