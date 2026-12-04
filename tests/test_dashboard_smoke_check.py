"""Ensure dashboard smoke checks do not require scientific UI dependencies."""

import subprocess
import sys
from pathlib import Path


def test_smoke_checker_import_without_site_packages():
    """Import the checker without Streamlit or other optional packages."""
    root = Path(__file__).resolve().parents[1]

    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; import Dashboards.smoke_check; assert 'streamlit' not in sys.modules",
        ],
        cwd=root,
        check=True,
    )


def test_smoke_checker_is_not_a_pytest_module():
    """Prevent the standalone checker from being collected as a test."""
    root = Path(__file__).resolve().parents[1]

    assert not (root / "Dashboards" / "smoke_test.py").exists()
    assert (root / "Dashboards" / "smoke_check.py").is_file()


def test_apptest_checker_shutdown_resources(tmp_path):
    """The optional UI checker must explicitly release Streamlit's shared directory."""
    import importlib.util
    import os

    import pytest

    try:
        available = importlib.util.find_spec("streamlit") is not None
    except ModuleNotFoundError:
        available = False
    if not available:
        pytest.skip("Standalone AppTest shutdown requires the dashboard environment")
    root = Path(__file__).resolve().parents[1]
    for module in ("Dashboards.table_check", "Dashboards.smoke_check"):
        result = subprocess.run(
            [sys.executable, "-W", "error", "-m", module],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "DDOS_DASHBOARD_CONFIG": str(tmp_path / "missing.json")},
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "ResourceWarning" not in result.stderr, result.stderr
        assert "Traceback" not in result.stderr, result.stderr
