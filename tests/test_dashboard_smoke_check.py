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
            (
                "import sys; "
                "import results_dashboard.smoke_check; "
                "assert 'streamlit' not in sys.modules"
            ),
        ],
        cwd=root,
        check=True,
    )


def test_smoke_checker_is_not_a_pytest_module():
    """Prevent the standalone checker from being collected as a test."""
    root = Path(__file__).resolve().parents[1]

    assert not (root / "results_dashboard" / "smoke_test.py").exists()
    assert (root / "results_dashboard" / "smoke_check.py").is_file()
