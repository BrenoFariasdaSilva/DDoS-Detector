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

from Dashboards.augmentation_check import check_augmentation
from Dashboards.fixtures import create_fixtures
from Dashboards.theme_check import check_theme_persistence
from Dashboards.preferences_check import check_workspace_preferences
from Dashboards.profiles import PROFILES
from Dashboards.table_browser_check import check_inventory_table


def output_path(path: Path, real_results: bool) -> Path:
    """Keep screenshots containing actual results outside the checkout."""
    resolved = path.resolve()
    if real_results and resolved.is_relative_to(Path(__file__).resolve().parent.parent):
        raise ValueError("Real-data screenshots must be stored outside the repository")
    return resolved


def main():
    """Launch loopback-only Streamlit and capture each page with Chromium."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url-path", default="DDoS-Detector")
    parser.add_argument("--results-root", type=Path, help="Use existing experiment results instead of fixtures")
    args = parser.parse_args()
    try:
        args.output = output_path(args.output, args.results_root is not None)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = args.results_root.resolve() if args.results_root else Path(directory)
        if not args.results_root:
            create_fixtures(root)
            # A second scope makes restoration tests detect incorrect server filtering.
            other = root / "Other" / "Converted" / "data.csv"
            other.parent.mkdir(parents=True)
            other.write_text("feature,label\n2,Benign\n", encoding="utf-8")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        base_path = args.base_url_path.strip("/")
        url = f"http://127.0.0.1:{port}/{base_path + '/' if base_path else ''}"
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
                    f"--server.baseUrlPath={base_path}",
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
                        with urlopen(url + "_stcore/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(0.2)
                else:
                    raise RuntimeError("Streamlit health endpoint did not become ready")
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    check_theme_persistence(browser, url)
                    if not args.results_root:
                        check_workspace_preferences(browser, url)
                        check_inventory_table(browser, url)
                    page = browser.new_page(viewport={"width": 1500, "height": 1000})
                    page.goto(url)
                    page.get_by_text("DDoS-Detector — Experiment Analytics", exact=True).wait_for(timeout=30000)
                    pages = [
                        "Overview",
                        *[profile.title for profile in PROFILES.values()],
                        "Research Workspace",
                        "Methodology Comparison",
                        "Data Explorer",
                        "Data Sources",
                        "Metric Definitions",
                    ]
                    for index, name in enumerate(pages):
                        if index:
                            control = page.get_by_test_id("stSidebar").get_by_role("combobox").first
                            control.click()
                            page.get_by_role("option", name=name, exact=True).click()
                            page.get_by_role(
                                "heading",
                                name=name if name != "Research Workspace" else "Research workspace",
                                exact=True,
                            ).first.wait_for(timeout=30000)
                        if page.get_by_test_id("stException").count():
                            raise AssertionError(f"Application error on {name}")
                        if name == "Overview":
                            page.locator(".js-plotly-plot").first.wait_for(timeout=30000)
                        if name == "Methodology Comparison" and args.results_root:
                            page.get_by_text("Selected cohort:", exact=False).wait_for(timeout=30000)
                        for appearance, color in (("Light", "#F5F9FE"), ("Dark", "#0B121C")):
                            page.get_by_test_id("stSidebar").get_by_text(appearance, exact=True).click()
                            page.wait_for_function(
                                "color =>"
                                " getComputedStyle(document.documentElement)"
                                ".getPropertyValue('--ddos-background').trim() === color",
                                arg=color,
                            )
                            if page.locator(".js-plotly-plot").count():
                                surface = "#FFFFFF" if appearance == "Light" else "#142333"
                                page.wait_for_function(
                                    "color => [...document.querySelectorAll('.js-plotly-plot')].every(plot =>"
                                    " plot._fullLayout?.paper_bgcolor?.toUpperCase() === color)",
                                    arg=surface,
                                    timeout=30000,
                                )
                            if name == "Data Sources":
                                page.wait_for_timeout(500)
                            if page.get_by_test_id("stException").count():
                                raise AssertionError(
                                    f"Application error on {name} in {appearance}: "
                                    + page.get_by_test_id("stException").first.inner_text()
                                )
                            page.screenshot(
                                path=args.output
                                / f"{index:02d}-{name.lower().replace(' ', '-')}-{appearance.lower()}.png",
                                full_page=True,
                            )
                        if name == "Research Workspace":
                            analysis = page.get_by_role("combobox", name="Research analysis")
                            analysis.click()
                            modes = page.get_by_role("option").all_text_contents()
                            page.keyboard.press("Escape")
                            for mode_index, mode in enumerate(modes):
                                analysis.click()
                                page.get_by_role("option", name=mode, exact=True).click()
                                if page.get_by_test_id("stException").count():
                                    raise AssertionError(f"Application error in research mode {mode}")
                                for appearance in ("Light", "Dark"):
                                    page.get_by_test_id("stSidebar").get_by_text(appearance, exact=True).click()
                                    page.screenshot(
                                        path=args.output / f"research-{mode_index:02d}-{appearance.lower()}.png",
                                        full_page=True,
                                    )
                        if name == "Methodology Comparison" and args.results_root:
                            view = page.get_by_role("combobox", name="Analysis view")
                            view.press("ArrowDown")
                            view.fill("Coverage and audit")
                            view.press("ArrowDown")
                            page.get_by_role("option", name="Coverage and audit", exact=True).click()
                            plan_heading = page.get_by_role("heading", name="Planned task coverage")
                            plan_heading.wait_for(timeout=30000)
                            if page.get_by_test_id("stException").count():
                                raise AssertionError("Methodology plan coverage raised an application error")
                            plan_heading.evaluate(
                                "(element) => element.scrollIntoView({block: 'start', behavior: 'instant'})"
                            )
                            page.screenshot(path=args.output / "methodology-plan-coverage.png")
                            view.press("ArrowDown")
                            view.fill("Source discrepancy")
                            view.press("ArrowDown")
                            page.get_by_role("option", name="Source discrepancy", exact=True).click()
                            missing_report = page.get_by_text("Discrepancy counts are unknown.", exact=False).first
                            missing_report.wait_for(timeout=30000)
                            if page.get_by_test_id("stException").count():
                                raise AssertionError("Methodology source discrepancy raised an application error")
                            missing_report.evaluate(
                                "(element) => element.scrollIntoView({block: 'center', behavior: 'instant'})"
                            )
                            page.screenshot(path=args.output / "methodology-source-discrepancy.png")
                            page.set_viewport_size({"width": 390, "height": 844})
                            page.get_by_test_id("stExpandSidebarButton").wait_for(timeout=30000)
                            page.wait_for_function(
                                "document.querySelector('[data-testid=stSidebar]')?.getBoundingClientRect().right <= 1"
                            )
                            page.get_by_role("heading", name="Methodology Comparison").scroll_into_view_if_needed()
                            page.screenshot(path=args.output / "methodology-mobile.png")
                            if page.evaluate(
                                "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2"
                            ):
                                raise AssertionError("Methodology mobile page overflows horizontally")
                            page.set_viewport_size({"width": 1500, "height": 1000})
                            view.press("ArrowDown")
                            view.fill("Matched comparison")
                            view.press("ArrowDown")
                            page.get_by_role("option", name="Matched comparison", exact=True).click()
                            evidence = page.get_by_role("combobox", name="Comparison evidence")
                            evidence.press("ArrowDown")
                            evidence.fill("All for audit")
                            evidence.press("ArrowDown")
                            page.get_by_role("option", name="All for audit", exact=True).click()
                            page.get_by_text("Download complete four-table analysis", exact=True).click()
                            page.get_by_role("button", name="Prepare four tables").click()
                            download_button = page.get_by_role("button", name="Download four tables (ZIP)")
                            download_button.wait_for(timeout=30000)
                            with page.expect_download() as transfer:
                                download_button.click()
                            if transfer.value.suggested_filename != "methodology-comparison.zip":
                                raise AssertionError("Methodology four-table export has an unexpected filename")
                            chart = page.get_by_role("combobox", name="Paired chart")
                            chart.press("ArrowDown")
                            chart.fill("Paired dumbbell")
                            chart.press("ArrowDown")
                            page.get_by_role("option", name="Paired dumbbell", exact=True).click()
                            page.wait_for_function(
                                "[...document.querySelectorAll('.js-plotly-plot')].some(plot => "
                                "plot.data?.length === 3 && plot.data.every(trace => trace.type === 'scatter'))",
                                timeout=30000,
                            )
                            if page.get_by_test_id("stException").count():
                                raise AssertionError("Methodology paired chart raised an application error")
                            chart.evaluate("(element) => element.scrollIntoView({block: 'start', behavior: 'instant'})")
                            page.screenshot(path=args.output / "methodology-paired-chart.png")
                            view.press("ArrowDown")
                            view.fill("Absolute heatmap")
                            view.press("ArrowDown")
                            page.get_by_role("option", name="Absolute heatmap", exact=True).click()
                            page.wait_for_function(
                                "[...document.querySelectorAll('.js-plotly-plot')].some(plot => "
                                "plot.data?.some(trace => trace.type === 'heatmap'))",
                                timeout=30000,
                            )
                            if page.get_by_test_id("stException").count():
                                raise AssertionError("Methodology absolute heatmap raised an application error")
                            page.get_by_role("combobox", name="Heatmap run").evaluate(
                                "(element) => element.scrollIntoView({block: 'start', behavior: 'instant'})"
                            )
                            page.screenshot(path=args.output / "methodology-absolute-heatmap.png")
                            page.get_by_role("button", name="Reset methodology controls").click()
                            try:
                                page.wait_for_function(
                                    "document.querySelector('input[aria-label=\"Analysis view\"]')?.value "
                                    "=== 'Overview'",
                                    timeout=30000,
                                )
                            except PlaywrightTimeoutError as exc:
                                raise AssertionError(
                                    f"Methodology reset did not select Overview: {view.input_value()!r}"
                                ) from exc
                            if evidence.input_value() != "Strict and historical":
                                raise AssertionError("Methodology reset did not restore comparison evidence")
                            if page.get_by_test_id("stException").count():
                                raise AssertionError("Methodology reset raised an application error")
                    dashboard = page.get_by_test_id("stSidebar").get_by_role("combobox").first
                    dashboard.click()
                    page.get_by_role("option", name="Overview", exact=True).click()
                    page.get_by_text("DDoS-Detector — Experiment Analytics", exact=True).wait_for(timeout=30000)
                    for appearance, foreground in (("Light", "rgb(20, 40, 61)"), ("Dark", "rgb(241, 247, 255)")):
                        page.get_by_test_id("stSidebar").get_by_text(appearance, exact=True).click()
                        page.set_viewport_size({"width": 390, "height": 844})
                        icon = page.get_by_test_id("stExpandSidebarButton").get_by_test_id("stIconMaterial")
                        icon.wait_for(timeout=30000)
                        page.wait_for_function(
                            """color => getComputedStyle(document.querySelector(
                                '[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"]'
                            )).color === color""",
                            arg=foreground,
                        )
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        page.screenshot(path=args.output / f"mobile-overview-{appearance.lower()}.png", full_page=True)
                        page.set_viewport_size({"width": 1500, "height": 1000})
                    if not args.results_root:
                        check_augmentation(browser, url, root, args.output)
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
