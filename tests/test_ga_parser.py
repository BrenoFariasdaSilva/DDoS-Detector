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
from utils import ga_cli

_SOURCE = "1406225e5784062c97932ea53370cc416339eb561ba458bf2497515b11c4de3c"
_METADATA = "4796dbdc6c9e3b20c88d82ea65d1923ec4b05209385e07a08ce9c8da0ad85674"


@pytest.fixture
def feature_search(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load only reviewed parser and configuration functions, replacing operational boundaries."""
    source = Path(__file__).resolve().parents[1] / "genetic_algorithm.py"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review genetic search source before extracting parser declarations")
    lines = (82, 288, 308, 392, 439, 489, 527, 544, 576, 617, 697, 729)
    functions = {node.lineno: node for node in ast.walk(ast.parse(data)) if isinstance(node, ast.FunctionDef)}
    selected: list[ast.stmt] = [functions[line] for line in lines]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [source.name])
    captured: list[argparse.ArgumentParser] = []

    def record() -> argparse.ArgumentParser:
        """Retain the actual full parser while leaving parse_args and its error handling intact."""
        captured.append(build_cli_parser())
        return captured[-1]

    scope: dict[str, Any] = {
        "__file__": source.name,
        "build_cli_parser": record,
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


def test_feature_search_defaults(feature_search: SimpleNamespace) -> None:
    """Retain the initial study, split, scheduling and export defaults without a local file."""
    args = feature_search.parse_cli_args()
    settings = feature_search.initialize_config(args.config, args)
    assert settings == feature_search.get_default_config()
    execution = settings["execution"]
    assert execution["resume_progress"] and execution["play_sound"] and execution["runs"] == 5
    assert not execution["skip_train_if_model_exists"] and not execution["verbose"]
    assert settings["dataset"]["test_size"] == 0.2 and settings["dataset"]["files_to_ignore"] == []
    study = settings["genetic_algorithm"]
    assert (study["min_pop"], study["max_pop"], study["n_generations"]) == (20, 20, 200)
    assert (study["cxpb"], study["mutpb"]) == (0.5, 0.01)
    assert study["early_stop"] == {"acc_threshold": 0.75, "folds": 3, "generations": 10}
    assert study["cross_validation"]["n_folds"] == 10
    assert study["multiprocessing"] == {
        "n_jobs": -1,
        "cpu_processes": None,
        "hybrid_cpu_budget": None,
        "performance_candidate": False,
        "migrate_hybrid_from": None,
        "migrate_v2_from": None,
    }
    assert study["resource_monitor"]["enabled"] and study["resource_monitor"]["interval_seconds"] == 30
    assert study["export"]["results_dir"] == "Feature_Analysis/Genetic_Algorithm"
    assert study["export"]["results_filename"] == "Genetic_Algorithm_Results.csv"
    assert settings["telegram"]["progress_pct"] == 10


def test_feature_search_files(feature_search: SimpleNamespace) -> None:
    """Prefer YAML in discovery order and route an explicit environment file to its own reader."""
    Path(".env").write_text("FIXTURE=yes\n", encoding="utf-8")
    assert feature_search.load_config_file() == {"FIXTURE": "yes"}
    Path("config.yml").write_text("execution: {runs: 7}", encoding="utf-8")
    assert feature_search.load_config_file() == {"execution": {"runs": 7}}
    Path("config.yaml").write_text("execution: {runs: 8}", encoding="utf-8")
    assert feature_search.load_config_file() == {"execution": {"runs": 8}}
    assert feature_search.load_config_file("config.yml") == {"execution": {"runs": 7}}
    assert feature_search.load_config_file("absent.yaml") == {}
    feature_search.dotenv_values.assert_called_once_with(".env")
    assert feature_search.load_config_file(".env") == {"FIXTURE": "yes"}


@pytest.mark.parametrize("argv,enabled", [([], True), (["--no-resume"], False), (["--no-res"], False)])
def test_feature_search_resume(feature_search: SimpleNamespace, argv: list[str], enabled: bool) -> None:
    """Compare supervisor eligibility with worker resumption and require a literal true policy."""
    sys.argv[1:] = argv
    args = feature_search.parse_cli_args()
    for configured in (True, False):
        config = {"execution": {"resume_progress": configured}}
        expected = enabled and configured
        assert feature_search._ga_oom_recovery_allowed(config, argv) is expected
        merged = feature_search.merge_configs(feature_search.get_default_config(), config, args)
        assert merged["execution"]["resume_progress"] is expected
    assert not feature_search._ga_oom_recovery_allowed({"execution": {"resume_progress": 1}}, argv)
    assert not feature_search._ga_oom_recovery_allowed({"execution": None}, argv)


def test_feature_search_overrides(feature_search: SimpleNamespace) -> None:
    """Preserve zeros, an empty ignore list, repeated arguments and CLI process-title priority."""
    from utils.process_name import resolve_runtime_process_name

    Path("study.yml").write_text(
        "execution: {runs: 2, process_name: configured}\ndataset: {files_to_ignore: [old.csv]}\n"
        "genetic_algorithm: {mutpb: 0.4, min_pop: 31}\n",
        encoding="utf-8",
    )
    sys.argv[1:] = [
        "--config=study.yml",
        "--process-name=study one",
        "--target-column=first",
        "--target-column=Class",
        "--csv-path=trial set.csv",
        "--files-to-ignore",
        "--test-size=0.3",
        "--runs=9",
        "--runs=3",
        "--verbose",
        "--no-sound",
        "--skip-train",
        "--no-monitor",
        "--monitor-interval=8",
        "--max-pop=32",
        "--n-generations=100",
        "--cxpb=0",
        "--mutpb=0",
        "--cv-folds=5",
        "--early-stop-acc=0.8",
        "--early-stop-folds=2",
        "--early-stop-gens=4",
        "--cpu-processes=2",
        "--n-jobs=1",
        "--hybrid-cpu-budget=6",
        "--ga-performance-candidate",
        "--telegram-progress-pct=20",
        "--results_dir=study results",
        "--results_filename=study.csv",
    ]
    args = feature_search.parse_cli_args()
    feature_search.set_runtime_process_name.assert_called_once_with("study one", script_path="genetic_algorithm.py")
    config = feature_search.initialize_config(args.config, args)
    feature_search.selection_training.configure.assert_called_once_with(config, "Class")
    assert resolve_runtime_process_name(args.process_name, config=config) == "study one"
    assert resolve_runtime_process_name(None, config=config) == "configured"
    assert args.csv_path == "trial set.csv"
    assert config["dataset"]["files_to_ignore"] == [] and config["dataset"]["test_size"] == 0.3
    assert config["telegram"]["progress_pct"] == 20
    execution = config["execution"]
    assert execution["runs"] == 3 and execution["verbose"]
    assert execution["skip_train_if_model_exists"] and not execution["play_sound"]
    study = config["genetic_algorithm"]
    assert (study["min_pop"], study["max_pop"], study["n_generations"]) == (31, 32, 100)
    assert (study["cxpb"], study["mutpb"]) == (0, 0)
    assert study["early_stop"] == {"acc_threshold": 0.8, "folds": 2, "generations": 4}
    assert study["cross_validation"]["n_folds"] == 5
    scheduling = study["multiprocessing"]
    assert scheduling["cpu_processes"] == 2 and scheduling["n_jobs"] == 1
    assert scheduling["hybrid_cpu_budget"] == 6 and scheduling["performance_candidate"]
    assert not study["resource_monitor"]["enabled"] and study["resource_monitor"]["interval_seconds"] == 8
    assert study["export"]["results_dir"] == "study results" and study["export"]["results_filename"] == "study.csv"


@pytest.mark.parametrize("version", ["hybrid", "v2"])
def test_feature_search_migration_paths(feature_search: SimpleNamespace, version: str) -> None:
    """Retain the requested source path during merging without opening any recovery snapshot."""
    sys.argv[1:] = [f"--migrate-ga-{version}-from", "previous study", "--files-to-ignore", "a.csv", "b.csv"]
    args = feature_search.parse_cli_args()
    config = feature_search.initialize_config(args.config, args)
    assert config["genetic_algorithm"]["multiprocessing"][f"migrate_{version}_from"] == "previous study"
    assert config["dataset"]["files_to_ignore"] == ["a.csv", "b.csv"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--unknown"],
        ["--runs=bad"],
        ["--no-resume=yes"],
        ["--results-dir=x"],
        ["--auto-restart-on-oom", "--no-auto-restart-on-oom"],
        ["--boot-recovery=bad"],
    ],
)
def test_feature_search_rejections(
    feature_search: SimpleNamespace, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject malformed values, conflicting flags and incorrect export spelling before naming."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as result:
        feature_search.parse_cli_args()
    assert result.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "error:" in err
    feature_search.set_runtime_process_name.assert_not_called()
    feature_search.send_exception_via_telegram.assert_not_called()


def test_feature_guidance(feature_search: SimpleNamespace, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Render the pinned CLI twice without writes, stream output or another process title change."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_ga import feature_notes

    feature_search.parse_cli_args()
    parser = feature_search.captured[0]
    expected = snapshot(parser)
    assert sha256(expected.encode()).hexdigest() == _METADATA
    notes = feature_notes()
    assert len(notes) == 43
    page = render_arguments(parser, expected, notes)
    assert page == render_arguments(parser, expected, feature_notes())
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
    feature_search.set_runtime_process_name.assert_called_once()
    feature_search.send_exception_via_telegram.assert_not_called()
    for action in parser._actions:
        for flag in action.option_strings:
            assert flag in page.replace(",", " ").split()
    assert page.count("Training-v1 rejects any nonempty legacy source") == 2
    for detail in (
        "Last list replaces earlier lists",
        "dataset.min_test_fraction",
        "genetic_algorithm.multiprocessing.hybrid_cpu_budget",
        "Selecting an existing .env or other non-YAML file disables OOM supervision even with --auto-restart-on-oom",
        "Training-v1/<24-character digest of the CSV filename>/",
        "Windows caps the available count at 61",
        "execution.resume_progress",
        "genetic_algorithm.oom_recovery.enabled",
        "Genetic_Algorithm_Results.csv",
    ):
        assert detail in page


def test_feature_guidance_drift(feature_search: SimpleNamespace) -> None:
    """Reject each possible omission, duplicate notes and stale parser metadata."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_ga import feature_notes

    feature_search.parse_cli_args()
    parser = feature_search.captured[0]
    expected = snapshot(parser)
    notes = feature_notes()
    for index in range(len(notes)):
        with pytest.raises(ValueError, match="missing argument note"):
            render_arguments(parser, expected, notes[:index] + notes[index + 1 :])
    with pytest.raises(ValueError, match="duplicate argument note"):
        render_arguments(parser, expected, (*notes, notes[0]))
    parser.description = "Unreviewed change"
    with pytest.raises(ValueError, match="parser metadata differs"):
        render_arguments(parser, expected, notes)


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Check the production parser's invocation name and the original worker contract on every construction."""
    parser = ga_cli.build_cli_parser(prog)
    assert parser.prog == ("genetic_algorithm.py" if prog is None else prog)
    if prog is None:
        assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    return parser


def test_feature_factory(feature_search: SimpleNamespace) -> None:
    """Require the worker's formatter, option metadata, native output and omitted defaults."""
    original = feature_search.parse_cli_args()
    reference = feature_search.captured[0]
    candidate = build_cli_parser()
    assert candidate.formatter_class is reference.formatter_class
    assert snapshot(candidate) == snapshot(reference)
    assert candidate.format_help() == reference.format_help()
    assert candidate.parse_args([]) == original


def feature_guidance(prog: str) -> str:
    """Render complete search guidance from a fresh parser without reading configuration."""
    from Scripts.help_ga import options, section

    return section(options(prog))


def test_offline_feature_guidance(
    feature_search: SimpleNamespace, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Compare repeatable offline guidance with the full worker page without side effects."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_ga import feature_notes

    feature_search.parse_cli_args()
    parser = feature_search.captured[0]
    reference = render_arguments(parser, snapshot(parser), feature_notes())
    sys.argv[1:] = ["--config=missing.yaml", "--unknown"]
    assert feature_guidance(parser.prog) == feature_guidance(parser.prog) == reference
    assert build_cli_parser("alternate.py").prog == "alternate.py"
    feature_search.set_runtime_process_name.assert_called_once()
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())


def test_offline_feature_overrides(feature_search: SimpleNamespace) -> None:
    """Preserve repeated options, empty lists, explicit zero, resume and recovery overrides."""
    argv = [
        "--target-column=first",
        "--target-column=Attack Type",
        "--files-to-ignore",
        "one.csv",
        "two.csv",
        "--files-to-ignore",
        "--test-size=0.25",
        "--n-jobs=-1",
        "--n-jobs=1",
        "--hybrid-cpu-budget=2",
        "--ga-performance-candidate",
        "--no-resume",
        "--disable-provenance",
        "--boot-recovery=auto",
        "--oom-restart-delay=0",
        "--results_dir=output folder",
    ]
    sys.argv[1:] = argv
    assert build_cli_parser().parse_args(argv) == feature_search.parse_cli_args()


@pytest.mark.parametrize(
    "argv,code",
    [
        (["-h"], 0),
        (["--help"], 0),
        (["--unknown"], 2),
        (["--no-resume=yes"], 2),
        (["--runs=invalid"], 2),
        (["--boot-recovery=unknown"], 2),
        (["--auto-restart-on-oom", "--no-auto-restart-on-oom"], 2),
        (["--enable-provenance", "--disable-provenance"], 2),
    ],
)
def test_offline_feature_streams(
    argv: list[str], code: int, feature_search: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """Match the worker's native help, error streams and exit status byte for byte."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as original:
        feature_search.parse_cli_args()
    expected = capsys.readouterr()
    with pytest.raises(SystemExit) as candidate:
        build_cli_parser().parse_args(argv)
    assert candidate.value.code == original.value.code == code
    assert capsys.readouterr() == expected
    feature_search.set_runtime_process_name.assert_not_called()
