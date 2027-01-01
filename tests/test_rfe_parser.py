"""Characterize RFE argument parsing and option precedence without importing the worker."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple
from unittest.mock import Mock

import pytest
import yaml

from Scripts.parser_metadata import snapshot
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "02f8c0d87ce34562b0ffb31faec83bf94586876969cf476aa860c614434e4a04"
_STRUCTURE = "24573f961c803384cb156feebf64cdf80d98391cc7e5362834442d2151a9269c"


@pytest.fixture
def elimination(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Extract six RFE functions with temporary YAML paths and inert naming, target and notification hooks."""
    source = Path(__file__).resolve().parents[1] / "rfe.py"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review RFE parser and configuration functions before extraction")
    functions = {node.lineno: node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef)}
    lines = (395, 454, 486, 539, 556, 622)
    selected: list[ast.stmt] = [functions[line] for line in lines]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [source.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Capture the RFE parser before it consumes the fixture's argument vector."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    scope: dict[str, Any] = {
        "__file__": str(tmp_path / source.name),
        "argparse": SimpleNamespace(ArgumentParser=record),
        "Any": Any,
        "Dict": Dict,
        "Optional": Optional,
        "Tuple": Tuple,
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


def test_rfe_contract(
    elimination: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pin RFE declarations using a scoped delegate only after checking rejection of anonymous cache conversion."""
    cli = elimination.parse_cli_args()
    parser = elimination.captured[0]
    assert len(parser._actions) == 29
    assert sum(len(action.option_strings) for action in parser._actions) == 30
    assert cli.pop("verbose") is cli.pop("skip_train_if_model_exists") is False
    assert len(cli) == 20 and all(value is None for value in cli.values())
    assert "process_name" not in cli and "provenance_enabled" not in cli
    elimination.set_runtime_process_name.assert_called_once_with(None, script_path=elimination.__file__)
    elimination.send_exception_via_telegram.assert_not_called()
    action = parser._option_string_actions["--caching_enabled"]
    convert = action.type
    with pytest.raises(ValueError, match="stable named parser binding"):
        snapshot(parser)

    def cache_switch(value: str) -> bool:
        """Forward values to the RFE caching lambda during metadata capture."""
        return convert(value)

    with monkeypatch.context() as isolated:
        isolated.setattr(action, "type", cache_switch)
        # Pytest may qualify this test module with its package under importlib mode.
        expected = snapshot(parser)
        structure = expected.replace(f"{__name__}.test_rfe_contract.", "test_rfe_parser.test_rfe_contract.")
        isolated.setattr(Path, "open", Mock(side_effect=AssertionError("unexpected file access")))
        isolated.setattr("builtins.open", Mock(side_effect=AssertionError("unexpected file access")))
        _check_elimination_notes(parser, expected)
        _check_elimination_drift(parser, expected)
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
    assert action.type is convert
    assert sha256(structure.encode()).hexdigest() == _STRUCTURE


@pytest.mark.parametrize("value", ["1", "TRUE", "Yes", "Y", "0", "false", " true ", "Y ", "unexpected", ""])
def test_rfe_cache_switch(elimination: SimpleNamespace, value: str) -> None:
    """Check which untrimmed strings enable caching through the original RFE converter."""
    sys.argv[1:] = ["--caching_enabled=yes", f"--caching_enabled={value}"]
    original = elimination.parse_cli_args()["caching_enabled"]
    assert original is (value in {"1", "TRUE", "Yes", "Y"})
    assert build_cli_parser().parse_args(sys.argv[1:]).caching_enabled is original


@pytest.mark.parametrize(
    "argv, code",
    [
        (["-h"], 0),
        (["--help"], 0),
        (["--caching_enabled"], 2),
        (["--config=missing.yaml", "--help"], 0),
        (["--dataset-path=sample.csv"], 2),
        (["--n_features_to_select=bad"], 2),
        (["--verbose=false"], 2),
        (["--n_folds"], 2),
        (["--boot-recovery=unknown"], 2),
        (["--auto-restart-on-oom", "--no-auto-restart-on-oom"], 2),
        (["--enable-provenance", "--disable-provenance"], 2),
    ],
)
def test_rfe_streams(
    elimination: SimpleNamespace, argv: list[str], code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compare RFE parser exits and streams before the worker's outer handler can intercept SystemExit."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as stopped:
        elimination.parse_cli_args()
    assert stopped.value.code == code
    out, err = capsys.readouterr()
    with pytest.raises(SystemExit) as candidate:
        build_cli_parser().parse_args(argv)
    assert candidate.value.code == code
    assert capsys.readouterr() == (out, err)
    if code:
        assert not out and "error:" in err
    else:
        assert not err and out == elimination.captured[0].format_help()
    elimination.set_runtime_process_name.assert_not_called()
    elimination.selection_training.configure.assert_not_called()
    elimination.send_exception_via_telegram.assert_not_called()


def test_rfe_runtime_only(elimination: SimpleNamespace) -> None:
    """Keep title, provenance and recovery switches separate from the merged RFE configuration."""
    sys.argv.extend(
        [
            "--process-name=first",
            "--process-name=elimination one",
            "--no-auto-restart-on-oom",
            "--oom-restart-delay=0",
            "--disable-provenance",
            "--boot-recovery=auto",
        ]
    )
    cli = elimination.parse_cli_args()
    assert "process_name" not in cli
    assert cli["auto_restart_on_oom"] is False and cli["oom_restart_delay"] == 0
    assert cli["provenance_enabled"] is False and cli["boot_recovery"] == "auto"
    elimination.set_runtime_process_name.assert_called_once_with("elimination one", script_path=elimination.__file__)
    config, sources = elimination.get_config(cli)
    assert config == {**elimination.get_default_config(), "dataset": {}}
    assert config["rfe"]["selection"] == {"n_features_to_select": 10, "step": 1}
    assert config["rfe"]["model"] == {"estimator": "random_forest", "random_state": 42}
    assert config["rfe"]["export"]["results_dir"] == "Feature_Analysis/RFE"
    assert config["rfe"]["export"]["results_filename"] == "RFE_Results.csv"
    assert sources == {"rfe": "merged"}
    elimination.selection_training.configure.assert_called_once_with(config, None)
    elimination.send_exception_via_telegram.assert_not_called()


def test_rfe_discovery(elimination: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefer local YAML to the example, accept flat profiles and resolve explicit files from the caller."""
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    for file, step in (("config.yaml.example", 2), ("config.yaml", 3), ("caller/my profile.yaml", 4)):
        profile: dict[str, dict[str, object]] = {
            "selection": {"n_features_to_select": None, "step": step},
            "execution": {"verbose": True, "skip_train_if_model_exists": True},
        }
        with (tmp_path / file).open("w", encoding="utf-8") as stream:
            yaml.safe_dump(profile if step == 4 else {"rfe": profile}, stream)
        if step == 4:
            sys.argv.append("--config=my profile.yaml")
        config, sources = elimination.get_config(elimination.parse_cli_args())
        assert config["rfe"]["selection"] == profile["selection"]
        assert config["rfe"]["execution"] == {**profile["execution"], "dataset_path": None}
        assert sources == {"rfe": "merged"}
    sys.argv.append("--config=missing.yaml")
    config, _ = elimination.get_config(elimination.parse_cli_args())
    assert config == {**elimination.get_default_config(), "dataset": {}}


def test_rfe_overrides(elimination: SimpleNamespace) -> None:
    """Preserve explicit zeros and false, distinguish the target override and retain unmodified YAML fields."""
    profile = {
        "dataset": {"target_column": "Label", "label_candidates": ["Class"], "other": 1},
        "rfe": {
            "execution": {"dataset_path": "old.csv"},
            "model": {"random_state": 99},
            "selection": {"n_features_to_select": 2, "step": 3},
            "export": {"results_csv_columns": ["dataset"]},
        },
    }
    with Path("config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(profile, stream)
    sys.argv.extend(
        [
            "--target-column=Attack Type",
            "--dataset_path=new input.csv",
            "--verbose",
            "--skip_train_if_model_exists",
            "--estimator=custom",
            "--random_state=0",
            "--n_features_to_select=6",
            "--n_features_to_select=4",
            "--step=2",
            "--n_folds=3",
            "--n_jobs=0",
            "--cpu_processes=3",
            "--caching_enabled=no",
            "--pickle_protocol=0",
            "--results_dir=export folder",
            "--results_filename=sample.csv",
        ]
    )
    config, sources = elimination.get_config(elimination.parse_cli_args())
    elimination.selection_training.configure.assert_called_once_with(config, "Attack Type")
    assert config["dataset"] == {"target_column": "Label", "label_candidates": ["Class"]}
    rfe = config["rfe"]
    assert rfe["execution"] == {"dataset_path": "new input.csv", "verbose": True, "skip_train_if_model_exists": True}
    assert rfe["model"] == {"estimator": "custom", "random_state": 0}
    assert rfe["selection"] == {"n_features_to_select": 4, "step": 2}
    assert rfe["cross_validation"] == {"n_folds": 3}
    assert rfe["multiprocessing"] == {"n_jobs": 0, "cpu_processes": 3}
    assert rfe["caching"] == {"enabled": False, "pickle_protocol": 0}
    assert rfe["export"] == {
        "results_dir": "export folder",
        "results_filename": "sample.csv",
        "results_csv_columns": ["dataset"],
    }
    assert sources == {"rfe": "merged"}
    elimination.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize(
    "option, message",
    [
        ("--n_features_to_select=0", "n_features_to_select must be an int > 0 or null"),
        ("--step=-1", "step must be an int > 0"),
        ("--n_folds=1", "n_folds must be an int > 1"),
        ("--cpu_processes=0", "cpu_processes must be an int >= 1"),
        ("--pickle_protocol=6", "pickle_protocol must be int between 0 and 5"),
    ],
)
def test_rfe_configuration_errors(elimination: SimpleNamespace, option: str, message: str) -> None:
    """Propagate RFE validation failures after the isolated notification attempt."""
    sys.argv.append(option)
    with pytest.raises(ValueError, match=message) as raised:
        elimination.get_config(elimination.parse_cli_args())
    elimination.set_runtime_process_name.assert_called_once_with(None, script_path=elimination.__file__)
    assert elimination.send_exception_via_telegram.call_args.args[:2] == (ValueError, raised.value)


def test_rfe_invalid_profile(elimination: SimpleNamespace) -> None:
    """Capture the RFE merge failure for a nonempty YAML list before target configuration."""
    with Path("invalid.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(["unexpected"], stream)
    sys.argv.append("--config=invalid.yaml")
    with pytest.raises(AttributeError, match="has no attribute 'items'") as raised:
        elimination.get_config(elimination.parse_cli_args())
    elimination.selection_training.configure.assert_not_called()
    assert elimination.send_exception_via_telegram.call_args.args[:2] == (AttributeError, raised.value)


def _check_elimination_notes(parser: argparse.ArgumentParser, expected: str) -> None:
    """Render all RFE spellings twice and check the distinctions between parsed and effective settings."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_rfe import elimination_notes

    notes = elimination_notes()
    assert len(notes) == 29
    page = render_arguments(parser, expected, notes)
    assert page == render_arguments(parser, expected, elimination_notes())
    words = page.replace(",", " ").split()
    for action in parser._actions:
        for flag in action.option_strings:
            assert flag in words
    for detail in (
        "A missing file leaves worker defaults",
        "the worker replaces the CLI title",
        "rfe.execution.dataset_path",
        "dataset.label_candidates",
        "a strict majority of folds",
        "100-tree random forest",
        "Zero is explicit. Stratify the 80/20 split",
        "Cap folds at the smallest training class size",
        "Configuration accepts zero but forest fitting rejects it",
        "It does not create a process pool",
        "ignoring case without trimming",
        "fold checkpoints use JSON",
        "./Logs/rfe.log",
        "Supervised retries only reuse verified bundles",
        "Training-v1/<24-character digest of the CSV filename>/",
        "rfe.export.results_csv_columns",
        "rfe.oom_recovery.enabled",
        "rfe.boot_recovery.policy",
    ):
        assert detail in page


def _check_elimination_drift(parser: argparse.ArgumentParser, expected: str) -> None:
    """Reject missing and repeated RFE guidance, changed help aliases and altered selection defaults."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_rfe import elimination_notes

    notes = elimination_notes()
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
    with pytest.raises(ValueError, match="duplicate argument note"):
        render_arguments(parser, expected, (*notes, notes[0]))
    for flag, field, value in (("-h", "option_strings", ["--help"]), ("--step", "default", 1)):
        with pytest.MonkeyPatch.context() as isolated:
            isolated.setattr(parser._option_string_actions[flag], field, value)
            with pytest.raises(ValueError, match="parser metadata differs"):
                render_arguments(parser, expected, notes)


def cache_enabled(value: str) -> bool:
    """Enable RFE caching only for untrimmed 1, true, yes or y tokens, ignoring letter case."""
    return str(value).lower() in ("1", "true", "yes", "y")


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Construct fresh RFE declarations without consuming arguments, applying a title or reading configuration."""
    parser = argparse.ArgumentParser(prog=prog, description="Run RFE pipeline")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--n_features_to_select", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--estimator", type=str, default=None)
    parser.add_argument("--random_state", type=int, default=None)
    parser.add_argument("--n_folds", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=None)
    parser.add_argument("--cpu_processes", type=int, default=None)
    parser.add_argument("--caching_enabled", type=cache_enabled, default=None)
    parser.add_argument("--pickle_protocol", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip_train_if_model_exists", action="store_true")
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Override results directory for RFE exports (overrides config.rfe.export.results_dir)",
    )
    parser.add_argument(
        "--results_filename",
        type=str,
        default=None,
        help="Override results filename for RFE exports (overrides config.rfe.export.results_filename)",
    )
    parser.add_argument("--target-column", help="Classification target (overrides dataset.target_column)")
    add_oom_recovery_arguments(parser)
    return parser


def test_elimination_factory(elimination: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match native RFE syntax and defaults with only the anonymous converter replaced for structural comparison."""
    original = elimination.parse_cli_args()
    reference = elimination.captured[0]
    candidate = build_cli_parser()
    assert candidate.formatter_class is reference.formatter_class
    assert candidate.format_help() == reference.format_help()
    assert candidate.parse_args([]) == reference.parse_args([])
    assert vars(candidate.parse_args([])) == {**original, "process_name": None}
    action = reference._option_string_actions["--caching_enabled"]
    assert action.type.__name__ == "<lambda>"
    assert candidate._option_string_actions["--caching_enabled"].type is cache_enabled
    with monkeypatch.context() as isolated:
        isolated.setattr(action, "type", cache_enabled)
        assert snapshot(candidate) == snapshot(reference)


def test_elimination_inputs(elimination: SimpleNamespace) -> None:
    """Compare RFE namespaces and configuration handoff with repeats, explicit zeros and runtime options."""
    argv = [
        "--config=profile one.yaml",
        "--process-name=first",
        "--process-name=elimination one",
        "--dataset_path=training data.csv",
        "--target-column=Attack Type",
        "--n_features_to_select=6",
        "--n_features_to_select=2",
        "--step=2",
        "--estimator=random_forest",
        "--random_state=0",
        "--n_folds=3",
        "--n_jobs=-1",
        "--cpu_processes=2",
        "--caching_enabled=false",
        "--pickle_protocol=0",
        "--verbose",
        "--skip_train_if_model_exists",
        "--results_dir=export folder",
        "--results_filename=elimination.csv",
        "--no-auto-restart-on-oom",
        "--oom-restart-delay=0",
        "--disable-provenance",
        "--boot-recovery=auto",
    ]
    sys.argv[1:] = argv
    original = elimination.parse_cli_args()
    candidate = build_cli_parser().parse_args(argv)
    assert candidate == elimination.captured[0].parse_args(argv)
    elimination.set_runtime_process_name.assert_called_once_with(
        candidate.process_name, script_path=elimination.__file__
    )
    inputs = vars(candidate)
    assert inputs.pop("process_name") == "elimination one"
    assert inputs == original
    assert elimination.get_config(inputs) == elimination.get_config(original)
    elimination.send_exception_via_telegram.assert_not_called()


def elimination_guidance(prog: str) -> str:
    """Check the RFE baseline under its temporary delegate name and display the actual candidate binding."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_rfe import elimination_notes

    parser = build_cli_parser("rfe.py")
    # Normalize only the declared and effective converter references in the test snapshot.
    structure = snapshot(parser).replace(
        f'"{__name__}.cache_enabled"', '"test_rfe_parser.test_rfe_contract.<locals>.cache_switch"'
    )
    if sha256(structure.encode()).hexdigest() != _STRUCTURE:
        raise ValueError("RFE parser metadata differs from the reviewed structure")
    parser.prog = prog
    details = render_arguments(parser, snapshot(parser), elimination_notes())
    return parser.format_help() + "\nArgument details\n" + details


@pytest.mark.parametrize("prog", ["rfe.py", "alternate elimination.py"])
def test_offline_elimination_guidance(
    elimination: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    prog: str,
) -> None:
    """Reproduce RFE native help and notes without reading files, consuming argv or calling runtime hooks."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_rfe import elimination_notes

    sys.argv[0] = prog
    elimination.parse_cli_args()
    reference = elimination.captured[0]
    with monkeypatch.context() as isolated:
        isolated.setattr(reference._option_string_actions["--caching_enabled"], "type", cache_enabled)
        details = render_arguments(reference, snapshot(reference), elimination_notes())
    assert f"Converter: {__name__}.cache_enabled" in details
    expected = reference.format_help() + "\nArgument details\n" + details
    sys.argv[:] = ["other.py", "--config=missing.yaml", "--unknown"]
    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", Mock(side_effect=AssertionError("unexpected file access")))
        isolated.setattr("builtins.open", Mock(side_effect=AssertionError("unexpected file access")))
        assert elimination_guidance(prog) == elimination_guidance(prog) == expected
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
    elimination.set_runtime_process_name.assert_called_once_with(None, script_path=elimination.__file__)
    elimination.selection_training.configure.assert_not_called()
    elimination.send_exception_via_telegram.assert_not_called()


def test_offline_elimination_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block unreviewed RFE selection defaults even when the displayed program name differs."""
    changed = build_cli_parser("rfe.py")
    changed.set_defaults(n_features_to_select=10)
    monkeypatch.setattr(sys.modules[__name__], "build_cli_parser", Mock(return_value=changed))
    with pytest.raises(ValueError, match="parser metadata differs"):
        elimination_guidance("alternate.py")
