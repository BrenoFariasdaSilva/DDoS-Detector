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
        assert "WARNING" not in result.stderr, result.stderr
        assert "missing ScriptRunContext" not in result.stderr, result.stderr


def test_apptest_context_restores_nested_and_failed_checks():
    """A standalone check must return the thread's original session context."""
    import threading

    import pytest

    pytest.importorskip("streamlit")
    from streamlit.runtime.scriptrunner_utils.script_run_context import SCRIPT_RUN_CONTEXT_ATTR_NAME
    from Dashboards.smoke_check import app_test_context

    thread = threading.current_thread()
    original = getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME, None)
    with app_test_context(__file__):
        outer = getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME)
        assert outer is not original
        with pytest.raises(RuntimeError, match="injected failure"):
            with app_test_context(__file__):
                assert getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME) is not outer
                raise RuntimeError("injected failure")
        assert getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME) is outer
    assert getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME, None) is original
