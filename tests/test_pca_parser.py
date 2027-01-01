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


def test_pca_contract(
    projection: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
        expected = snapshot(parser)
        structure = expected.replace(f"{__name__}.test_pca_contract.", "test_pca_parser.test_pca_contract.")
        isolated.setattr(Path, "open", Mock(side_effect=AssertionError("unexpected file access")))
        isolated.setattr("builtins.open", Mock(side_effect=AssertionError("unexpected file access")))
        _check_projection_notes(parser, expected)
        _check_projection_drift(parser, expected)
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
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


def test_pca_runtime_only(projection: SimpleNamespace) -> None:
    """Keep naming, recovery and max_workers outside PCA overrides and retain built-in sources."""
    sys.argv.extend(
        [
            "--process-name=first",
            "--process-name=projection one",
            "--max_workers=5",
            "--no-auto-restart-on-oom",
            "--oom-restart-delay=0",
            "--disable-provenance",
            "--boot-recovery=auto",
        ]
    )
    cli = projection.parse_cli_args()
    assert "process_name" not in cli
    assert cli["max_workers"] == 5 and cli["cpu_processes"] is None
    assert cli["auto_restart_on_oom"] is False and cli["oom_restart_delay"] == 0
    assert cli["provenance_enabled"] is False and cli["boot_recovery"] == "auto"
    projection.set_runtime_process_name.assert_called_once_with("projection one", script_path=projection.__file__)
    config, sources = projection.get_config()
    assert config == projection.get_default_config()
    assert config["pca"]["multiprocessing"] == {"n_jobs": -1, "cpu_processes": 1}
    assert sources == {"pca": dict.fromkeys(config["pca"], "default")}
    projection.selection_training.configure.assert_called_once_with(config, None)
    projection.send_exception_via_telegram.assert_not_called()


def test_pca_discovery(projection: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Search beside the script, prefer local YAML to the example and resolve explicit paths from the caller."""
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    for file, seed in (("config.yaml.example", 11), ("config.yaml", 12), ("caller/profile one.yaml", 13)):
        profile = {"pca": {"model": {"random_state": seed}, "preprocessing": {"scale_data": False}}}
        with (tmp_path / file).open("w", encoding="utf-8") as stream:
            yaml.safe_dump(profile, stream)
        if seed == 13:
            sys.argv.append("--config=profile one.yaml")
        config, sources = projection.get_config()
        assert config["pca"]["model"] == {"estimator": "RandomForestClassifier", "random_state": seed}
        assert config["pca"]["preprocessing"] == {"scale_data": False, "remove_zero_variance": True}
        assert sources["pca"]["model"] == sources["pca"]["preprocessing"] == "config"
        assert sources["pca"]["execution"] == "default"


def test_pca_overrides(projection: SimpleNamespace) -> None:
    """Report section-level CLI precedence while retaining unmodified YAML and explicit false or zero values."""
    profile = {
        "pca": {
            "execution": {"dataset_path": "old.csv"},
            "model": {"random_state": 99},
            "dimensionality": {"n_components": 3, "n_components_list": [3, 5]},
            "preprocessing": {"remove_zero_variance": False},
            "caching": {"enabled": True, "pickle_protocol": 5},
        }
    }
    with Path("config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(profile, stream)
    sys.argv.extend(
        [
            "--target-column=Attack Type",
            "--dataset_path=new input.csv",
            "--verbose",
            "--skip_train_if_model_exists",
            "--random_state=0",
            "--n_components_list=1,2",
            "--n_components_list=4, ,2,4,",
            "--scale_data",
            "--no-scale_data",
            "--no-remove_zero_variance",
            "--remove_zero_variance",
            "--n_folds=3",
            "--n_jobs=-2",
            "--cpu_processes=3",
            "--max_workers=12",
            "--caching_enabled=no",
            "--pickle_protocol=0",
            "--results_dir=export folder",
            "--results_filename=sample.csv",
        ]
    )
    config, sources = projection.get_config()
    projection.selection_training.configure.assert_called_once_with(config, "Attack Type")
    pca = config["pca"]
    assert pca["execution"] == {"dataset_path": "new input.csv", "verbose": True, "skip_train_if_model_exists": True}
    assert pca["model"] == {"estimator": "RandomForestClassifier", "random_state": 0}
    assert pca["dimensionality"] == {"n_components": 3, "n_components_list": [4, 2, 4]}
    assert pca["preprocessing"] == {"scale_data": False, "remove_zero_variance": True}
    assert pca["cross_validation"] == {"n_folds": 3}
    assert pca["multiprocessing"] == {"n_jobs": -2, "cpu_processes": 3}
    assert pca["caching"] == {"enabled": False, "pickle_protocol": 0}
    assert pca["export"]["results_dir"] == "export folder"
    assert pca["export"]["results_filename"] == "sample.csv"
    assert sources == {"pca": dict.fromkeys(pca, "cli")}
    projection.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize(
    "argv, single, counts",
    [
        (["--n_components=3", "--n_components_list=bad"], 3, [3]),
        (["--n_components_list=2,5", "--n_components=4"], 4, [4]),
        (["--n_components=6", "--n_components=2"], 2, [2]),
        (["--n_components_list=, ,"], 8, []),
        (["--n_components_list=0,-1,4"], 8, [0, -1, 4]),
    ],
)
def test_pca_components(projection: SimpleNamespace, argv: list[str], single: int, counts: list[int]) -> None:
    """Prefer a single count in either order and distinguish list parsing from later training validation."""
    sys.argv[1:] = argv
    config, sources = projection.get_config()
    assert config["pca"]["dimensionality"] == {"n_components": single, "n_components_list": counts}
    assert sources["pca"]["dimensionality"] == "cli"
    projection.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize(
    "option, message",
    [
        ("--n_components=0", "n_components' must be an integer > 0"),
        ("--n_components_list=2,bad", "must be a comma-separated list of integers"),
        ("--n_folds=1", "n_folds' must be an integer >= 2"),
        ("--config=invalid.yaml", "must contain a YAML mapping"),
    ],
)
def test_pca_configuration_errors(projection: SimpleNamespace, option: str, message: str) -> None:
    """Surface conversion, validation and YAML errors to the caller with notification attempts confined to a mock."""
    with Path("invalid.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(["unexpected"], stream)
    sys.argv.append(option)
    with pytest.raises(ValueError, match=message) as raised:
        projection.get_config()
    projection.set_runtime_process_name.assert_called_once_with(None, script_path=projection.__file__)
    assert projection.send_exception_via_telegram.call_args.args[:2] == (ValueError, raised.value)


def _check_projection_notes(parser: argparse.ArgumentParser, expected: str) -> None:
    """Check test-only rendering for every spelling and the settings that differ from native descriptions."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_pca import projection_notes

    notes = projection_notes()
    assert len(notes) == 33
    page = render_arguments(parser, expected, notes)
    assert page == render_arguments(parser, expected, projection_notes())
    words = page.replace(",", " ").split()
    for action in parser._actions:
        for flag in action.option_strings:
            assert flag in words
    assert page.count("The last switch in this pair wins") == 4
    for detail in (
        "supervisor checks only config.yaml in the working directory",
        "main replaces the CLI title",
        "pca.execution.dataset_path",
        "A YAML scalar alone leaves the list intact",
        "Even a malformed --n_components_list is ignored",
        "At least one count must survive",
        "Zero is explicit. Seed the 80/20 split",
        "Ties favor fewer components",
        "main passes None regardless of this value",
        "pca.multiprocessing.cpu_processes",
        "Freshly spawned workers use -1 for a pool of one",
        "Only 1, true, yes and y enable it, ignoring case without trimming",
        "does not gate model export or component checkpoints",
        "Component checkpoints always use protocol 4",
        "Training-v1/<24-character digest of the CSV filename>/",
        "pca.export.results_csv_columns",
        "pca.oom_recovery.enabled",
        "pca.boot_recovery.policy",
    ):
        assert detail in page


def _check_projection_drift(parser: argparse.ArgumentParser, expected: str) -> None:
    """Reject omitted notes, duplicate coverage and changed help aliases under the bounded test conversion."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_pca import projection_notes

    notes = projection_notes()
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
    with pytest.raises(ValueError, match="duplicate argument note"):
        render_arguments(parser, expected, (*notes, notes[0]))
    with pytest.MonkeyPatch.context() as isolated:
        isolated.setattr(parser._option_string_actions["-h"], "option_strings", ["--help"])
        with pytest.raises(ValueError, match="parser metadata differs"):
            render_arguments(parser, expected, notes)


def cache_enabled(value: str) -> bool:
    """Enable caching for 1, true, yes or y regardless of case, treating all other untrimmed tokens as false."""
    return str(value).lower() in ("1", "true", "yes", "y")


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build a fresh PCA parser for the supplied invocation or argparse's default without starting the worker."""
    parser = argparse.ArgumentParser(prog=prog, description="PCA Feature Extraction & Evaluation Tool")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml (overrides auto-detection)")
    parser.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )
    parser.add_argument("--dataset_path", type=str, default=None, help="Path to the CSV dataset file")
    parser.add_argument(
        "--n_components",
        type=int,
        default=None,
        help="Single number of PCA components to test (overrides n_components_list)",
    )
    parser.add_argument(
        "--n_components_list", type=str, default=None, help="Comma-separated list of PCA component counts to test"
    )
    parser.add_argument(
        "--random_state", type=int, default=None, help="Random seed for reproducibility (overrides config)"
    )
    parser.add_argument(
        "--scale_data",
        dest="scale_data",
        action="store_true",
        default=None,
        help="Enable scaling (overrides config)",
    )
    parser.add_argument(
        "--no-scale_data", dest="scale_data", action="store_false", help="Disable scaling (overrides config)"
    )
    parser.add_argument(
        "--remove_zero_variance",
        dest="remove_zero_variance",
        action="store_true",
        default=None,
        help="Remove zero-variance features (overrides config)",
    )
    parser.add_argument(
        "--no-remove_zero_variance",
        dest="remove_zero_variance",
        action="store_false",
        help="Do not remove zero-variance features (overrides config)",
    )
    parser.add_argument("--max_workers", type=int, default=None, help="Number of parallel workers (overrides config)")
    parser.add_argument(
        "--n_folds", type=int, default=None, help="Number of CV folds (overrides config.cross_validation.n_folds)"
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None, help="Number of parallel jobs for estimators/CV (-1 uses all cores)"
    )
    parser.add_argument(
        "--cpu_processes",
        type=int,
        default=None,
        help="Number of CPU processes for multiprocessing (overrides config.multiprocessing.cpu_processes)",
    )
    parser.add_argument(
        "--caching_enabled",
        type=cache_enabled,
        default=None,
        help="Enable/disable caching (true/false). Overrides config.caching.enabled",
    )
    parser.add_argument("--pickle_protocol", type=int, default=None, help="Pickle protocol (0-5) to use when caching")
    parser.add_argument("--verbose", action="store_true", default=None, help="Enable verbose output (overrides config)")
    parser.add_argument(
        "--skip_train_if_model_exists",
        action="store_true",
        default=None,
        help="Skip training if exported model exists (overrides config)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Override results directory for PCA exports (overrides config.pca.export.results_dir)",
    )
    parser.add_argument(
        "--results_filename",
        type=str,
        default=None,
        help="Override results filename for PCA exports (overrides config.pca.export.results_filename)",
    )
    parser.add_argument("--target-column", help="Exact target name overriding dataset.target_column")
    add_oom_recovery_arguments(parser)
    return parser


def test_projection_factory(projection: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match the worker declarations after replacing only the anonymous cache converter for metadata capture."""
    original = projection.parse_cli_args()
    reference = projection.captured[0]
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


@pytest.mark.parametrize("value", ["1", "TrUe", "YES", "y", "0", "FALSE", " true ", "Y ", "unexpected", ""])
def test_projection_conversion(projection: SimpleNamespace, value: str) -> None:
    """Compare the named converter to the unmodified worker lambda through repeated CLI parsing."""
    argv = ["--caching_enabled=yes", "--caching_enabled", value]
    sys.argv[1:] = argv
    original = projection.parse_cli_args()
    assert build_cli_parser().parse_args(argv).caching_enabled is original["caching_enabled"]


def projection_guidance(prog: str) -> str:
    """Verify the baseline under its test delegate name and render the candidate's actual converter binding."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_pca import projection_notes

    parser = build_cli_parser("pca.py")
    # Only the declared and effective converter names differ from the pinned structural metadata.
    structure = snapshot(parser).replace(
        f'"{__name__}.cache_enabled"', '"test_pca_parser.test_pca_contract.<locals>.cache_switch"'
    )
    if sha256(structure.encode()).hexdigest() != _STRUCTURE:
        raise ValueError("PCA parser metadata differs from the reviewed structure")
    parser.prog = prog
    details = render_arguments(parser, snapshot(parser), projection_notes())
    return parser.format_help() + "\nArgument details\n" + details


@pytest.mark.parametrize("prog", ["pca.py", "alternate projection.py"])
def test_offline_projection_guidance(
    projection: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    prog: str,
) -> None:
    """Match worker help and all notes without reading settings, parsing live arguments or calling runtime services."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_pca import projection_notes

    sys.argv[0] = prog
    projection.parse_cli_args()
    reference = projection.captured[0]
    with monkeypatch.context() as isolated:
        isolated.setattr(reference._option_string_actions["--caching_enabled"], "type", cache_enabled)
        details = render_arguments(reference, snapshot(reference), projection_notes())
    assert f"Converter: {__name__}.cache_enabled" in details
    expected = reference.format_help() + "\nArgument details\n" + details
    sys.argv[:] = ["other.py", "--config=missing.yaml", "--unknown"]
    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", Mock(side_effect=AssertionError("unexpected file access")))
        isolated.setattr("builtins.open", Mock(side_effect=AssertionError("unexpected file access")))
        assert projection_guidance(prog) == projection_guidance(prog) == expected
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
    projection.set_runtime_process_name.assert_called_once_with(None, script_path=projection.__file__)
    projection.selection_training.configure.assert_not_called()
    projection.send_exception_via_telegram.assert_not_called()


def test_offline_projection_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a changed split seed default before formatting an alternate invocation."""
    changed = build_cli_parser("pca.py")
    changed.set_defaults(random_state=0)
    monkeypatch.setattr(sys.modules[__name__], "build_cli_parser", Mock(return_value=changed))
    with pytest.raises(ValueError, match="parser metadata differs"):
        projection_guidance("alternate.py")


def test_projection_inputs(projection: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the namespace, title removal and merged configuration for repeated switches and explicit zeros."""
    argv = [
        "--process-name=projection one",
        "--dataset_path=training data.csv",
        "--target-column=Attack Type",
        "--random_state=0",
        "--n_components_list=2, ,4",
        "--n_components=3",
        "--scale_data",
        "--no-scale_data",
        "--no-remove_zero_variance",
        "--remove_zero_variance",
        "--n_folds=3",
        "--n_jobs=-1",
        "--max_workers=4",
        "--cpu_processes=2",
        "--caching_enabled=false",
        "--pickle_protocol=0",
        "--verbose",
        "--skip_train_if_model_exists",
        "--results_dir=export folder",
        "--results_filename=projection.csv",
        "--no-auto-restart-on-oom",
        "--oom-restart-delay=0",
        "--disable-provenance",
        "--boot-recovery=auto",
    ]
    sys.argv[1:] = argv
    original = projection.parse_cli_args()
    candidate = build_cli_parser().parse_args(argv)
    assert candidate == projection.captured[0].parse_args(argv)
    projection.set_runtime_process_name.assert_called_once_with(candidate.process_name, script_path=projection.__file__)
    inputs = vars(candidate)
    assert inputs.pop("process_name") == "projection one"
    assert inputs == original
    expected = projection.get_config()
    monkeypatch.setitem(projection.get_config.__globals__, "parse_cli_args", Mock(return_value=inputs))
    assert projection.get_config() == expected
    projection.send_exception_via_telegram.assert_not_called()


@pytest.mark.parametrize(
    "argv, code",
    [
        (["-h"], 0),
        (["--help"], 0),
        (["--config=missing.yaml", "--help"], 0),
        (["--dataset-path=sample.csv"], 2),
        (["--n_components=bad"], 2),
        (["--caching_enabled"], 2),
        (["--no-scale_data=yes"], 2),
        (["--boot-recovery=unknown"], 2),
        (["--auto-restart-on-oom", "--no-auto-restart-on-oom"], 2),
        (["--enable-provenance", "--disable-provenance"], 2),
    ],
)
def test_projection_streams(
    projection: SimpleNamespace, argv: list[str], code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Match native output, diagnostics and exit codes before naming or exception notification."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as original:
        projection.parse_cli_args()
    expected = capsys.readouterr()
    with pytest.raises(SystemExit) as candidate:
        build_cli_parser().parse_args(argv)
    assert candidate.value.code == original.value.code == code
    assert capsys.readouterr() == expected
    projection.set_runtime_process_name.assert_not_called()
    projection.send_exception_via_telegram.assert_not_called()
