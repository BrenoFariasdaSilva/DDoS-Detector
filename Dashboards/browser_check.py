"""Run an isolated browser gallery smoke check using synthetic fixture results."""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from Dashboards.fixtures import create_fixtures
from Dashboards.theme_check import check_theme_persistence
from Dashboards.preferences_check import check_workspace_preferences
from Dashboards.profiles import PROFILES
from Dashboards.table_browser_check import check_inventory_table


def main():
    """Launch loopback-only Streamlit and capture each page with Chromium."""
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        create_fixtures(root)
        # A second scope makes restoration tests detect incorrect server filtering.
        other = root / "Other" / "Converted" / "data.csv"
        other.parent.mkdir(parents=True)
        other.write_text("feature,label\n2,Benign\n", encoding="utf-8")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "DDOS_RESULTS_ROOT": str(root),
            "DDOS_EXPLAINABILITY_ROOT": str(root / "Explainability"),
            "DDOS_MEMORY_WATCH_ROOT": str(root / "Memory_Watch"),
            "PYTHONPATH": str(Path.cwd()),
        }
        env.pop("DDOS_DASHBOARD_CONFIG", None)
        with (args.output / "streamlit.log").open("w") as log:
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "Dashboards/app.py",
                    "--server.address=127.0.0.1",
                    f"--server.port={port}",
                    "--server.headless=true",
                    "--browser.gatherUsageStats=false",
                    "--server.showEmailPrompt=false",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(100):
                    if server.poll() is not None:
                        raise RuntimeError("Streamlit exited before becoming healthy")
                    try:
                        with urlopen(url + "/_stcore/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(0.2)
                else:
                    raise RuntimeError("Streamlit health endpoint did not become ready")
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    check_theme_persistence(browser, url)
                    check_workspace_preferences(browser, url)
                    check_inventory_table(browser, url)
                    page = browser.new_page(viewport={"width": 1500, "height": 1000})
                    page.goto(url)
                    page.get_by_text(
                        "DDoS-Detector — Experiment Analytics", exact=True
                    ).wait_for(timeout=30000)
                    pages = [
                        "Overview",
                        *[profile.title for profile in PROFILES.values()],
                        "Research Workspace",
                        "Data Explorer",
                        "Data Sources",
                        "Metric Definitions",
                    ]
                    for index, name in enumerate(pages):
                        if index:
                            control = (
                                page.get_by_test_id("stSidebar")
                                .get_by_role("combobox")
                                .first
                            )
                            control.click()
                            page.get_by_role("option", name=name, exact=True).click()
                            page.get_by_role(
                                "heading",
                                name=name
                                if name != "Research Workspace"
                                else "Research workspace",
                                exact=True,
                            ).first.wait_for(timeout=30000)
                        if page.get_by_test_id("stException").count():
                            raise AssertionError(f"Application error on {name}")
                        page.screenshot(
                            path=args.output
                            / f"{index:02d}-{name.lower().replace(' ', '-')}.png",
                            full_page=True,
                        )
                    browser.close()
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
