"""Regression coverage for conditional dashboard dependency preparation."""

from pathlib import Path
from unittest.mock import patch

from results_dashboard.environment import (
    ensure_environment,
    environment_python,
)


def test_ready_environment_does_not_install(tmp_path):
    environment = tmp_path / "venv"
    requirements = tmp_path / "requirements.txt"

    requirements.write_text("streamlit>=1.68.0,<2\n")

    python = environment_python(environment)
    python.parent.mkdir(parents=True)
    python.touch()

    with (
        patch(
            "results_dashboard.environment.dependencies_ready",
            return_value=True,
        ),
        patch("results_dashboard.environment.subprocess.run") as run,
    ):
        ensure_environment(environment, requirements)

    run.assert_not_called()


def test_missing_dependencies_are_installed(tmp_path):
    environment = tmp_path / "venv"
    requirements = tmp_path / "requirements.txt"

    requirements.write_text("streamlit>=1.68.0,<2\n")

    python = environment_python(environment)
    python.parent.mkdir(parents=True)
    python.touch()

    with (
        patch(
            "results_dashboard.environment.dependencies_ready",
            side_effect=[False, True],
        ),
        patch("results_dashboard.environment.subprocess.run") as run,
    ):
        ensure_environment(environment, requirements)

    commands = [call.args[0] for call in run.call_args_list]

    assert len(commands) == 2

    assert commands[0][:4] == [
        str(python),
        "-m",
        "pip",
        "install",
    ]

    assert "--quiet" in commands[0]
    assert commands[1] == [str(python), "-m", "pip", "check"]


def test_environment_python_returns_path(tmp_path):
    assert isinstance(environment_python(tmp_path), Path)
