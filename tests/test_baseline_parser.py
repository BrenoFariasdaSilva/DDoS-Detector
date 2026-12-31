"""Freeze the evaluation CLI before moving help ahead of operational imports."""

import argparse

import pytest

from utils.baseline_cli import parser as build_parser


@pytest.fixture
def parser() -> argparse.ArgumentParser:
    """Exercise the same lightweight parser as the worker with a stable display name."""
    return build_parser("main.py")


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


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_native_help(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str], flag: str) -> None:
    """Require ordered option spellings and successful native help on stdout alone."""
    names = [name for action in parser._actions for name in action.option_strings]
    assert names == [
        "-h",
        "--help",
        "--process-name",
        "--config",
        "--target-column",
        "--boot-recovery",
        "--enable-provenance",
        "--disable-provenance",
        "--provenance-dir",
        "--provenance-policy",
        "--auto-restart-on-oom",
        "--no-auto-restart-on-oom",
        "--oom-max-restart-attempts",
        "--oom-restart-delay",
        "--oom-restart-backoff-factor",
        "--oom-restart-max-delay",
    ]
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args([flag])
    assert stopped.value.code == 0
    output = capsys.readouterr()
    assert output.err == "" and output.out == parser.format_help()
    assert "Modular DDoS detection evaluation framework" in " ".join(output.out.split())
    words = output.out.replace(",", " ").split()
    assert all(name in words for name in names)


def test_explicit_options(parser: argparse.ArgumentParser) -> None:
    """Preserve repeated overrides, spaces, typed recovery settings and explicit opt-outs."""
    args = parser.parse_args(
        [
            "--config=local settings.yaml",
            "--process-name=baseline worker",
            "--target-column=old",
            "--target-column=Label",
            "--boot-recovery=disabled",
            "--disable-provenance",
            "--provenance-policy=strict",
            "--provenance-dir=local records",
            "--no-auto-restart-on-oom",
            "--oom-max-restart-attempts=0",
            "--oom-restart-delay=0.25",
            "--oom-restart-backoff-factor=1.5",
            "--oom-restart-max-delay=2.5",
        ]
    )
    assert type(args.oom_max_restart_attempts) is int
    assert args.auto_restart_on_oom is False and args.provenance_enabled is False
    enabled = parser.parse_args(["--enable-provenance", "--auto-restart-on-oom"])
    assert enabled.auto_restart_on_oom is True and enabled.provenance_enabled is True
    assert vars(args) == {
        "config": "local settings.yaml",
        "process_name": "baseline worker",
        "target_column": "Label",
        "boot_recovery": "disabled",
        "provenance_enabled": False,
        "provenance_policy": "strict",
        "provenance_dir": "local records",
        "auto_restart_on_oom": False,
        "oom_max_restart_attempts": 0,
        "oom_restart_delay": 0.25,
        "oom_restart_backoff_factor": 1.5,
        "oom_restart_max_delay": 2.5,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["--process=worker"],
        ["--config"],
        ["--boot-recovery=yes"],
        ["--provenance-policy=unknown"],
        ["--enable-provenance", "--disable-provenance"],
        ["--no-auto-restart-on-oom", "--auto-restart-on-oom"],
        ["--oom-max-restart-attempts=0.5"],
        ["--oom-restart-delay=soon"],
    ],
)
def test_parser_errors(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    """Reject abbreviations, missing values, conflicts, unknown choices and invalid numbers."""
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(argv)
    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert output.out == "" and "main.py" in output.err
