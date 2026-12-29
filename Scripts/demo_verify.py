"""Verify the CPU analysis package, dashboard and a real isolated Chromium page."""

import importlib
import sys
from importlib.metadata import distributions
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    """Fail closed on dependency drift or a browser without working JavaScript."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pins = Path(sys.prefix) / "requirements-demo.lock"
    expected = {}
    for line in pins.read_text(encoding="utf8").splitlines():
        if line.startswith((" ", "#")):
            continue
        requirement = Requirement(line.rstrip(" " + chr(92)))
        if requirement.marker is None or requirement.marker.evaluate():
            expected[canonicalize_name(requirement.name)] = str(requirement.specifier).removeprefix("==")
    actual = {canonicalize_name(d.name): d.version for d in distributions()}
    if expected != actual:
        raise RuntimeError(f"Unexpected packages or versions: {sorted(expected.items() ^ actual.items())}")
    for module in (
        "ablation",
        "utils.ablation.runner",
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "matplotlib",
        "optuna",
        "Dashboards.analytics",
        "streamlit",
        "plotly",
        "kaleido",
        "yaml",
        "psutil",
    ):
        importlib.import_module(module)
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(headless=True)
        try:
            if browser.version != "145.0.7632.6":
                raise RuntimeError(f"Unexpected Chromium version {browser.version}")
            page = browser.new_page(offline=True)
            page.set_content("<main>CPU demo</main>")
            if page.locator("main").inner_text() != "CPU demo" or page.evaluate("6*7") != 42:
                raise RuntimeError("Browser content verification failed")
            print(f"Verified {len(expected)} packages and Chromium {browser.version}")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
