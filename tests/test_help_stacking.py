"""Check staged Stacking help against native actions and configuration consumers without starting the worker."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from Scripts.help_arguments import Note, _argument
from Scripts.help_stacking import data_notes
from utils.stacking import cli_config, dataset_metadata, target_resolution


@pytest.fixture
def parser() -> argparse.ArgumentParser:
    """Supply the real shared declarations with inert count converters for cases outside cache validation."""
    cli = argparse.ArgumentParser(prog="stacking.py")
    cli_config.register_pipeline_options(cli, int, int)
    return cli


def _pages(parser: argparse.ArgumentParser, flags: tuple[str, ...], notes: tuple[Note, ...]) -> dict[str, str]:
    """Render a reviewed subset in declaration order and reject omitted configuration precedence per action."""
    actions = [action for action in parser._actions if action.option_strings[0] in flags]
    assert tuple(action.option_strings[0] for action in actions) == flags
    assert tuple(note.key for note in notes) == tuple((flag,) for flag in flags)
    formatter = argparse.HelpFormatter(parser.prog, width=100)
    pages = {}
    for flag, action, note in zip(flags, actions, notes, strict=True):
        with pytest.raises(ValueError, match="missing argument detail"):
            _argument(formatter, action, replace(note, precedence=""))
        pages[flag] = "\n".join(_argument(formatter, action, note))
    return pages


def test_data_guidance(parser: argparse.ArgumentParser) -> None:
    """Match all ten dataset controls with their operational settings and target-specific output scope."""
    flags = (
        "--verbose",
        "--csv",
        "--dataset-path",
        "--target-column",
        "--combined-files",
        "--separate-files",
        "--both",
        "--stacking-results-dir",
        "--dataset-file-format",
        "--augmentation-file-format",
    )
    pages = _pages(parser, flags, data_notes())
    for flag, detail in zip(
        flags,
        (
            "execution.verbose",
            "execution.csv_file",
            "execution.dataset_path",
            "dataset.target_column",
            "stacking.combined_files_evaluation",
            "stacking.combined_files_evaluation",
            "--both",
            "stacking.results_dir",
            "stacking.dataset_file_format",
            "stacking.augmentation_file_format",
        ),
        strict=True,
    ):
        assert detail in pages[flag]
    assert "Target-v1-" in pages["--target-column"]
    assert "--both wins in any position" in pages["--both"]
    for flag in ("--dataset-file-format", "--augmentation-file-format"):
        assert "falls back to .csv" in pages[flag] and "loader rejects unsupported" in pages[flag]


@pytest.mark.parametrize(
    "argv, combined, mode",
    [
        ([], True, "combined_files"),
        ([], False, "separate_files"),
        (["--separate-files", "--combined-files"], False, "combined_files"),
        (["--combined-files", "--separate-files"], True, "separate_files"),
        (["--both", "--combined-files"], False, "both"),
        (["--separate-files", "--both"], True, "both"),
    ],
)
def test_dataset_mode(parser: argparse.ArgumentParser, argv: list[str], combined: bool, mode: str) -> None:
    """Verify that both outranks the last single-mode switch and CLI resolution replaces the YAML mode."""
    config: dict[str, Any] = {
        "execution": {"execution_mode": "both"},
        "stacking": {"combined_files_evaluation": combined},
    }
    args = parser.parse_args(argv)
    assert cli_config.resolve_cli_execution_mode(config, args) == mode
    cli_config.apply_execution_overrides(config, args)
    assert config["execution"]["execution_mode"] == mode


def test_dataset_scope(parser: argparse.ArgumentParser, tmp_path: Path) -> None:
    """Preserve spaces and override YAML using the exact CLI target as the output namespace before I/O."""
    config: dict[str, Any] = {"execution": {"csv_file": "old.csv"}, "dataset": {"target_column": "old"}}
    target = "Attack Type"
    args = parser.parse_args(
        [
            "--verbose",
            "--dataset-path",
            str(tmp_path),
            "--csv=sample input.csv",
            "--stacking-results-dir=trial results",
            "--target-column",
            target,
            "--target-column",
            target,
            "--dataset-file-format=CSV",
            "--dataset-file-format=PARQUET",
            "--augmentation-file-format=unknown",
        ]
    )
    cli_config.apply_execution_overrides(config, args)
    cli_config.apply_feature_and_memory_overrides(config, args)
    target_resolution.configure_target(config, args)
    assert config["dataset"]["target_column"] == target
    assert config["execution"]["verbose"] is True
    assert config["execution"]["dataset_path"] == str(tmp_path)
    assert config["execution"]["csv_file"] == "sample input.csv"
    settings = config["stacking"]
    assert Path(settings["results_dir"]) == Path("trial results") / (
        "Target-v1-" + sha256(target.encode()).hexdigest()[:24]
    )
    assert dataset_metadata.resolve_format_extension(settings["dataset_file_format"]) == ".parquet"
    assert dataset_metadata.resolve_format_extension(settings["augmentation_file_format"]) == ".csv"
    assert not list(tmp_path.iterdir())


def test_target_conflicts(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Reject different case on repeated target names and refuse blank overrides before dataset selection."""
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(["--target-column=label", "--target-column=Label"])
    assert stopped.value.code == 2 and "conflicting --target-column values" in capsys.readouterr().err
    with pytest.raises(ValueError, match="nonempty column"):
        target_resolution.configure_target({}, parser.parse_args(["--target-column= "]))
