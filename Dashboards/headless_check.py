"""Run dashboard research tests with UI-only dependencies deliberately unavailable."""

import importlib.abc
import os
from pathlib import Path
import sys

# These packages are dashboard-only for the analytical paths under test. Playwright
# may be installed in the scientific venv, but those paths must not need it.
UI_PACKAGES = frozenset({"plotly", "streamlit", "kaleido", "playwright"})


class BlockUIImports(importlib.abc.MetaPathFinder):
    """Emulate a clean scientific interpreter without visualization packages."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in UI_PACKAGES:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


def main():
    """Run every dashboard and cache-statistics test, without optional UI imports."""
    import pytest

    loaded = UI_PACKAGES.intersection(sys.modules)
    if loaded:
        raise RuntimeError(f"UI packages already imported before isolation: {loaded}")
    # Third-party pytest plugins are not part of the dependency contract being tested.
    # The normal full framework test invocation retains its usual plugin settings.
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.meta_path.insert(0, BlockUIImports())
    paths = sorted(str(path) for path in Path("tests").glob("test_dashboard*.py"))
    if not paths:
        raise RuntimeError("Run headless_check from the repository root")
    paths.extend(
        [
            "tests/test_cache_statistics_analysis.py",
            "tests/test_cache_statistics_export.py",
        ]
    )
    return pytest.main(["-q", "--tb=short", *paths])


if __name__ == "__main__":
    raise SystemExit(main())
