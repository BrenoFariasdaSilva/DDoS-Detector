"""Verify Make help independently of normal launchers and prerequisites."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from utils.ablation.configuration import parser

MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"


def test_ablation_usage() -> None:
    """Require the offline ablation options to retain every parser action in order."""
    cli = parser()
    formatter = cli._get_formatter()
    expected = []
    for action in cli._actions:
        expected.append(formatter._format_action_invocation(action))
        if action.help:
            expected.append(action.help)
    source = MAKEFILE.read_text(encoding="utf-8")
    usage = source.split("override define ABLATION_USAGE\n")[1].split("\nendef")[0]
    assert usage.split() == " ".join(expected).split()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Isolate Make from project dependencies and record any shell invocation."""
    if os.name != "posix" or not shutil.which("make"):
        pytest.skip("The shell sentinel requires POSIX and GNU Make")
    root = tmp_path / "project with spaces"
    root.mkdir()
    shutil.copyfile(MAKEFILE, root / "Makefile")
    sentinel = root / "sentinel"
    sentinel.write_text('#!/bin/sh\necho attempted >> marker\nexit 97\n', encoding="utf-8")
    sentinel.chmod(0o700)
    return root


def invoke(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run with no executable search path outside the fixture and fail on shell use."""
    make = shutil.which("make")
    assert make
    result = subprocess.run(
        [make, "-j4", "SHELL=./sentinel", *args],
        cwd=root,
        env={"HOME": str(root), "PATH": str(root)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert sorted(p.name for p in root.iterdir()) == ["Makefile", "sentinel"]
    return result


@pytest.mark.parametrize(
    "goal",
    [
        "clean",
        "stop-experiments",
        "main",
        "ablation-help",
        "help",
        "hyperparameters_optimization",
        "stacking",
        "stacking-full",
    ],
)
def test_help_routes(checkout: Path, goal: str) -> None:
    """Resolve all spellings identically without evaluating operational variables."""
    outputs = set()
    for args in (
        (goal, "help"),
        ("help", goal),
        ("help", f"TARGET={goal}"),
        (goal, "ARGS=--help"),
        (goal, "ARGS=-h"),
        (goal, 'ARGS="--help"'),
    ):
        result = invoke(checkout, "VENV=$(shell echo probe)", "DETACH=True", *args)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[0] == f"make {goal}"
        if goal == "hyperparameters_optimization":
            assert "--trial-workers-by-model MODEL=COUNT" in result.stdout
            assert "--adaptive-trials refills" in result.stdout and "--no-adaptive-trials" in result.stdout
        if goal in {"stacking", "stacking-full"}:
            assert "--allow-generator-holdout is a CLI switch, default off" in result.stdout
            assert "GeneratorHoldout subdirectory" in result.stdout
        outputs.add(result.stdout)
    assert len(outputs) == 1


@pytest.mark.parametrize(
    "args",
    [
        ("help", "TARGET="),
        ("help", "TARGET=clean main"),
        ("help", "TARGET=$(shell echo probe)"),
        ("help", "TARGET=unknown"),
        ("unknown", "help"),
        ("clean", "help", "main"),
        ("clean", "help", "TARGET=clean"),
        ("clean", "help", "MAKECMDGOALS=clean"),
        ("ablation-help", "clean"),
        ("ablation-help", "ARGS=--cleanup"),
        ("main", 'ARGS=--config "with spaces" --help'),
        ("clean", "ARGS=--help --force"),
        ("clean", r"ARGS=--config O\'Neil --help --name D\'Arcy"),
        ("clean", r'ARGS=--config "a\\" --help --other "b\\"'),
        ("main", "ARGS=--verbose -h"),
        ("help", "ARGS=--quiet"),
        ("ARGS=--help",),
    ],
)
def test_reject_ambiguous_help(checkout: Path, args: tuple[str, ...]) -> None:
    """Fail closed even when an operational goal precedes an invalid selector."""
    result = invoke(checkout, *args)
    assert result.returncode != 0
    assert "***" in result.stderr


def test_ordinary_dry_runs(checkout: Path) -> None:
    """Retain non-help substrings and registry destinations on the ordinary graph."""
    for goal, option, recipe in (
        ("clean", "ARGS=--helpful", "rm -rf"),
        ("clean", 'ARGS=--dataset-path "saved --help results"', "rm -rf"),
        ("clean", "ARGS=--config 'file -h name'", "rm -rf"),
        ("telegram-registry", "TARGET=user@host", "utils.telegram_registry serve"),
    ):
        result = invoke(checkout, "-n", "OS=Windows_NT", goal, option)
        assert result.returncode == 0, result.stderr
        assert recipe in result.stdout
