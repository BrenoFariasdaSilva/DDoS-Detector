"""Regression coverage for conditional dashboard dependency preparation."""

from pathlib import Path
from unittest.mock import patch

from Dashboards.environment import (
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
            "Dashboards.environment.dependencies_ready",
            return_value=True,
        ),
        patch("Dashboards.environment.subprocess.run") as run,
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
            "Dashboards.environment.dependencies_ready",
            side_effect=[False, True],
        ),
        patch("Dashboards.environment.subprocess.run") as run,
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


def test_dashboard_clean_demo_on_linux(tmp_path, capsys):
    """Verify the independent locked installation in the network-enabled dashboard CI job."""
    import json
    import os
    import subprocess
    import sys

    import pytest

    if (
        os.environ.get("GITHUB_WORKFLOW") != "Dashboard validation"
        or os.environ.get("RUNNER_OS") != "Linux"
        or os.environ.get("GITHUB_ACTIONS") != "true"
    ):
        pytest.skip("Online Linux dashboard job only. Run make demo-smoke for local installation checks.")
    root = Path(__file__).resolve().parents[1]
    parent = tmp_path / "clean demo"
    parent.mkdir()
    for target in ("demo-lock-check", "demo-smoke"):
        args = ["make", target, f"PYTHON_CMD={sys.executable}"]
        if target == "demo-smoke":
            args.append(f'ARGS=--demo-parent "{parent}"')
        proc = subprocess.run(args, cwd=root, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout[-1800:] + proc.stderr[-1800:]
        if target == "demo-smoke":
            report = json.loads(proc.stdout.splitlines()[-1])
            assert report["environment"] is None and report["platform"] == "linux"
            assert report["total_seconds"] > 0 and report["seconds"]["dashboard"] > 0
            assert "All dashboard navigation smoke checks passed." in proc.stdout
            assert "Verified 66 packages and Chromium 145.0.7632.6" in proc.stdout
            with capsys.disabled():
                print("Clean Linux demo", json.dumps(report, sort_keys=True))
    assert not list(parent.iterdir())

    # Exercise the public Make interface from a retained clean environment, then
    # remove this test's private installation and both generations of evidence.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=parent) as scratch:
        bootstrap = subprocess.run(
            ["make", "demo-bootstrap", f"PYTHON_CMD={sys.executable}", f'ARGS=--demo-parent "{scratch}"'],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        interpreter = Path(json.loads(bootstrap.stdout.splitlines()[-1])["environment"]) / "bin/python"
        for fits in (1, 0):
            run = subprocess.run(
                ["make", "demo", f"PYTHON_CMD={interpreter}"],
                cwd=root,
                env={**os.environ, "HOME": scratch, "PYTHONPATH": "", "ARGS": ""},
                text=True,
                capture_output=True,
            )
            assert run.returncode == 0, run.stderr[-1800:]
            result = json.loads(run.stdout.splitlines()[-1])
            assert result["fits"] == fits and result["pending"] == 0
            assert result["weighted_f1"] == 0.75 and Path(result["manifest"]).is_file()
            with capsys.disabled():
                print("Linux CPU control", fits, "fits, zero pending, weighted F1", result["weighted_f1"])
        recovery = subprocess.run(
            ["make", "--no-print-directory", "demo-recovery", f"PYTHON_CMD={interpreter}"],
            cwd=root,
            env={**os.environ, "HOME": scratch, "PYTHONPATH": "", "ARGS": ""},
            text=True,
            capture_output=True,
        )
        assert recovery.returncode == 0, recovery.stderr[-1800:]
        proof = json.loads(recovery.stdout)
        assert proof["completed"] == 2 and proof["preserved"] == 1 and proof["manifests"] == 6
        assert proof["pending"] == proof["repeated"] == proof["cancelled_restarts"] == 0
        with capsys.disabled():
            print("Linux recovery simulation verified", proof["launches"])
    assert not list(parent.iterdir())
